"""Native capture and playback without a live audio device or network access."""

import asyncio
import base64
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from gateway import native_client
from gateway.native_client import NativeDesktopClient


class CaptureHelper:
    def __init__(self) -> None:
        self.stdout = asyncio.StreamReader()
        self.stderr = None
        self.stdin = Mock(write=Mock(side_effect=self.request), drain=AsyncMock())
        self.returncode: int | None = None
        self.requests: list[dict] = []
        self.started = asyncio.Event()
        self.finished = asyncio.Event()

    def emit(self, event: dict) -> None:
        self.stdout.feed_data((json.dumps(event) + "\n").encode())

    def request(self, line: bytes) -> None:
        event = json.loads(line)
        self.requests.append(event)
        if event["method"] == "helper.hello":
            self.emit({"id": event["id"], "result": {"protocol": 1}})
        elif event["method"] == "capture.start":
            self.started.set()
        elif event["method"] == "capture.stop":
            self.emit({"id": "capture", "result": {"reason": "stopped"}})
            self.emit({"id": event["id"], "result": {}})
        elif event["method"] == "helper.shutdown":
            self.returncode = 0
            self.finished.set()
            self.stdout.feed_eof()
        else:
            pytest.fail(f"Unexpected helper request: {event['method']}")

    async def wait(self) -> int:
        await self.finished.wait()
        assert self.returncode is not None
        return self.returncode

    def terminate(self) -> None:
        self.returncode = -15
        self.finished.set()
        self.stdout.feed_eof()

    def kill(self) -> None:
        self.terminate()


@pytest.fixture
def builtin_executable(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> str:
    executable = tmp_path / "sglive-native-mic" / "sglive-native-mic"
    executable.parent.mkdir()
    executable.write_bytes(b"unused fake microphone executable")
    monkeypatch.setattr(native_client, "NATIVE_CAPTURE_HELPER", None)
    monkeypatch.setattr(native_client.tempfile, "gettempdir", lambda: str(tmp_path))
    return str(executable)


@pytest.mark.parametrize("beside_source", [False, True])
def test_playback_never_runs_a_legacy_capture_binary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    builtin_executable: str,
    beside_source: bool,
) -> None:
    """Older helpers ignore --playback and start recording, even with the mic off."""
    gateway = tmp_path / "gateway"
    gateway.mkdir()
    monkeypatch.setattr(native_client, "__file__", str(gateway / "native_client.py"))
    monkeypatch.setattr(native_client.shutil, "which", lambda _: None)
    monkeypatch.setattr(
        native_client, "settings", Mock(tts_base_url="http://speech/v1")
    )
    (gateway / "native_mic.swift").touch()
    (gateway / "native_mic.plist").touch()
    Path(builtin_executable).touch()
    if beside_source:
        (gateway / "sglive-native-mic").touch()
    else:
        pass
    client = NativeDesktopClient("ws://localhost:8900/ws")
    with pytest.raises(RuntimeError, match="component was not found"):
        asyncio.run(client.builtin_audio_executable())


@pytest.mark.parametrize("voice_processing", [False, True])
@pytest.mark.parametrize("external", [False, True])
def test_voice_processing_option_only_changes_builtin_capture_arguments(
    monkeypatch: pytest.MonkeyPatch,
    builtin_executable: str,
    voice_processing: bool,
    external: bool,
) -> None:
    """Raw capture must be explicit and must not change an external helper's protocol."""

    async def run() -> None:
        helper = CaptureHelper()
        helper.stderr = asyncio.StreamReader()
        spawn = AsyncMock(return_value=helper)
        monkeypatch.setattr(native_client.asyncio, "create_subprocess_exec", spawn)
        executable = builtin_executable
        monkeypatch.setattr(
            native_client, "NATIVE_MIC_VOICE_PROCESSING", voice_processing
        )
        if external:
            executable = "external-capture-helper"
            monkeypatch.setattr(native_client, "NATIVE_CAPTURE_HELPER", executable)
        else:
            helper.stderr.feed_data(b"READY\n")
        socket = AsyncMock()
        client = NativeDesktopClient("ws://127.0.0.1:8900/ws")
        client.socket = socket
        activation = asyncio.create_task(client.set_microphone(True))
        try:
            if external:
                await asyncio.wait_for(helper.started.wait(), 2)
                helper.emit({"method": "capture.started", "params": {}})
            else:
                pass
            await asyncio.wait_for(activation, 2)
            assert client.mic_active
            assert spawn.await_args.args == (
                executable,
                *(
                    ["--no-voice-processing"]
                    if not external and not voice_processing
                    else []
                ),
            )
            if external:
                assert helper.requests[-1]["params"] == {
                    "sampleRate": 16000,
                    "frameMs": 128,
                    "levelHz": 1,
                }
            else:
                assert helper.requests == []
        finally:
            activation.cancel()
            await asyncio.gather(activation, return_exceptions=True)
            await client.stop_capture()

    asyncio.run(run())


@pytest.mark.parametrize(
    "chinese, message",
    [
        (True, "麦克风回声消除无法启动，请检查输入输出设备；仍可输入文字指令。"),
        (
            False,
            "Echo cancellation could not start. Check the input and output devices. You can still type.",
        ),
    ],
)
def test_voice_processing_failure_preserves_text_without_retrying_raw_capture(
    monkeypatch: pytest.MonkeyPatch,
    builtin_executable: str,
    chinese: bool,
    message: str,
) -> None:
    """An unavailable echo canceller must not enable a raw microphone silently."""

    async def run() -> None:
        helper = CaptureHelper()
        helper.stderr = asyncio.StreamReader()
        spawn = AsyncMock(return_value=helper)
        monkeypatch.setattr(native_client.asyncio, "create_subprocess_exec", spawn)
        helper.stderr.feed_data(b"ERROR voice processing unavailable\n")
        helper.stderr.feed_eof()
        socket = AsyncMock()
        client = NativeDesktopClient("ws://127.0.0.1:8900/ws", chinese=chinese)
        client.socket = socket
        await client.set_microphone(True)
        states = [json.loads(call.args[0]) for call in socket.send.await_args_list]
        assert len(states) == 1 and states[0]["active"] is False
        assert states[0]["message"] == message
        assert spawn.await_count == 1
        assert spawn.await_args.args == (builtin_executable,)
        assert client.process is None and not client.mic_active
        assert client.socket is socket
        assert helper.finished.is_set() and helper.returncode == -15
        socket.close.assert_not_awaited()

    asyncio.run(run())


@pytest.mark.parametrize("ending", ["mute", "session_end"])
def test_native_microphone_waits_for_ready_frames_audio_and_closes_capture(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ending: str
) -> None:
    async def run() -> None:
        helper = CaptureHelper()
        spawn = AsyncMock(return_value=helper)
        monkeypatch.setattr(native_client.asyncio, "create_subprocess_exec", spawn)
        monkeypatch.setattr(
            native_client, "NATIVE_CAPTURE_HELPER", str(tmp_path / "capture-helper")
        )
        sent: list[str | bytes] = []
        frames_sent = asyncio.Event()

        async def send(message: str | bytes) -> None:
            sent.append(message)
            if sum(isinstance(value, bytes) for value in sent) == 2:
                frames_sent.set()

        socket = AsyncMock()
        socket.send.side_effect = send
        client = NativeDesktopClient("ws://127.0.0.1:8900/ws")
        client.socket = socket
        activation = asyncio.create_task(client.set_microphone(True))
        try:
            await asyncio.wait_for(helper.started.wait(), 2)
            assert not activation.done() and not client.mic_active
            socket.send.assert_not_awaited()
            assert helper.requests[-1] == {
                "id": "capture",
                "method": "capture.start",
                "params": {"sampleRate": 16000, "frameMs": 128, "levelHz": 1},
            }
            helper.emit({"method": "capture.started", "params": {"sampleRate": 16000}})
            payload = bytes(range(256)) * 32
            for fragment in (payload[:1800], payload[1800:5000], payload[5000:]):
                helper.emit(
                    {
                        "method": "capture.pcm",
                        "params": {"data": base64.b64encode(fragment).decode()},
                    }
                )
            await asyncio.wait_for(activation, 2)
            await asyncio.wait_for(frames_sent.wait(), 2)
            assert json.loads(sent[0]) == {
                "type": "mic_state",
                "active": True,
                "pending": False,
                "message": "",
            }
            assert [message for message in sent if isinstance(message, bytes)] == [
                payload[:4096],
                payload[4096:],
            ]
            if ending == "mute":
                await client.set_microphone(False)
                assert json.loads(sent[-1])["active"] is False
                assert client.socket is socket
                socket.close.assert_not_awaited()
            else:
                socket.__aiter__.return_value = [json.dumps({"type": "session_end"})]
                monkeypatch.setattr(
                    native_client, "connect", AsyncMock(return_value=socket)
                )
                await client.run()
                socket.close.assert_awaited_once()
                assert client.socket is None
            assert not client.mic_active and client.process is None
            assert client.reader is None and client.status_reader is None
            assert [event["method"] for event in helper.requests] == [
                "helper.hello",
                "capture.start",
                "capture.stop",
                "helper.shutdown",
            ]
            assert helper.returncode == 0
            spawn.assert_awaited_once()
        finally:
            activation.cancel()
            await asyncio.gather(activation, return_exceptions=True)
            await client.stop_capture()

    asyncio.run(run())


@pytest.mark.parametrize("ready_first", [False, True])
def test_native_microphone_failure_preserves_text_connection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ready_first: bool
) -> None:
    """A helper failure immediately after ready must never enable listening."""

    async def run() -> None:
        helper = CaptureHelper()
        monkeypatch.setattr(
            native_client, "NATIVE_CAPTURE_HELPER", str(tmp_path / "capture-helper")
        )
        monkeypatch.setattr(
            native_client.asyncio,
            "create_subprocess_exec",
            AsyncMock(return_value=helper),
        )
        socket = AsyncMock()
        client = NativeDesktopClient("ws://127.0.0.1:8900/ws")
        client.socket = socket
        activation = asyncio.create_task(client.set_microphone(True))
        try:
            await asyncio.wait_for(helper.started.wait(), 2)
            if ready_first:
                helper.emit(
                    {"method": "capture.started", "params": {"sampleRate": 16000}}
                )
            helper.emit(
                {"id": "capture", "error": {"message": "Microphone permission denied"}}
            )
            await asyncio.wait_for(activation, 2)
            states = [json.loads(call.args[0]) for call in socket.send.await_args_list]
            assert len(states) == 1
            assert states[0]["type"] == "mic_state" and states[0]["active"] is False
            assert "permission denied" in states[0]["message"]
            assert client.socket is socket and client.process is None
            assert not client.mic_active
            socket.close.assert_not_awaited()
            socket.__aiter__.return_value = [
                json.dumps({"type": "task", "text": "A typed command is running"}),
                json.dumps({"type": "session_end"}),
            ]
            monkeypatch.setattr(
                native_client, "connect", AsyncMock(return_value=socket)
            )
            await client.run()
            socket.close.assert_awaited_once()
        finally:
            activation.cancel()
            await asyncio.gather(activation, return_exceptions=True)
            await client.stop_capture()

    asyncio.run(run())


@pytest.mark.parametrize("chinese, message", [(True, "超时"), (False, "took too long")])
def test_native_microphone_timeout_preserves_text_connection_with_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, chinese: bool, message: str
) -> None:
    """Startup timeout must report a useful error while text remains available."""

    async def run() -> None:
        helper = CaptureHelper()
        monkeypatch.setattr(
            native_client, "NATIVE_CAPTURE_HELPER", str(tmp_path / "capture-helper")
        )
        monkeypatch.setattr(native_client, "STARTUP_SECONDS", 0)
        monkeypatch.setattr(
            native_client.asyncio,
            "create_subprocess_exec",
            AsyncMock(return_value=helper),
        )
        socket = AsyncMock()
        client = NativeDesktopClient("ws://127.0.0.1:8900/ws", chinese=chinese)
        client.socket = socket
        await client.set_microphone(True)
        state = json.loads(socket.send.await_args.args[0])
        assert state["type"] == "mic_state" and state["active"] is False
        assert message in state["message"]
        assert helper.returncode == 0 and helper.finished.is_set()
        assert client.process is None and not client.mic_active
        assert client.socket is socket
        socket.close.assert_not_awaited()

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["nonzero", "timeout", "cancelled"])
def test_failed_or_interrupted_swiftc_build_never_poisons_cached_executable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure: str
) -> None:
    """An interrupted or failed swiftc compile must not leave a corrupt cached binary."""

    async def run() -> None:
        cache_dir = tmp_path / "sglive-native-mic"
        executable = cache_dir / "sglive-native-mic"
        monkeypatch.setattr(native_client, "NATIVE_CAPTURE_HELPER", "")
        monkeypatch.setattr(native_client.tempfile, "gettempdir", lambda: str(tmp_path))
        monkeypatch.setattr(native_client.shutil, "which", lambda _: "/usr/bin/swiftc")
        if failure == "timeout":
            monkeypatch.setattr(native_client, "STARTUP_SECONDS", 0.02)

        started = asyncio.Event()
        killed = asyncio.Event()
        reaped = asyncio.Event()
        attempt = 0

        async def fake_swiftc(*args: object, **kwargs: object) -> Mock:
            nonlocal attempt
            attempt += 1
            out_path = Path(str(args[args.index("-o") + 1]))
            process = Mock()
            if attempt == 1:
                out_path.write_bytes(b"corrupt-partial-binary")
                if failure == "nonzero":
                    process.returncode = 1
                    process.communicate = AsyncMock(return_value=(b"", b"link failed"))
                    process.kill = Mock()
                    process.wait = AsyncMock(return_value=1)
                else:
                    process.returncode = None

                    def kill() -> None:
                        killed.set()
                        process.returncode = -9

                    async def wait() -> int:
                        await killed.wait()
                        reaped.set()
                        return -9

                    async def communicate() -> tuple[bytes, bytes]:
                        started.set()
                        await asyncio.Event().wait()
                        return b"", b""

                    process.kill = Mock(side_effect=kill)
                    process.wait = AsyncMock(side_effect=wait)
                    process.communicate = communicate
                return process

            out_path.write_bytes(b"valid-native-mic-binary")
            process.returncode = 0
            process.communicate = AsyncMock(return_value=(b"", b""))
            process.kill = Mock()
            process.wait = AsyncMock(return_value=0)
            return process

        spawn = AsyncMock(side_effect=fake_swiftc)
        monkeypatch.setattr(native_client.asyncio, "create_subprocess_exec", spawn)
        client = NativeDesktopClient("ws://127.0.0.1:8900/ws")

        if failure == "nonzero":
            with pytest.raises(RuntimeError):
                await client.microphone_executable()
        elif failure == "timeout":
            with pytest.raises(TimeoutError):
                await client.microphone_executable()
            assert killed.is_set() and reaped.is_set()
        else:
            task = asyncio.create_task(client.microphone_executable())
            await asyncio.wait_for(started.wait(), 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert killed.is_set() and reaped.is_set()

        assert not executable.exists()
        assert [item for item in cache_dir.iterdir() if item.is_file()] == []

        built = await client.microphone_executable()
        assert built == str(executable)
        assert executable.read_bytes() == b"valid-native-mic-binary"
        assert [item.name for item in cache_dir.iterdir() if item.is_file()] == [
            "sglive-native-mic"
        ]
        assert spawn.await_count == 2

        assert await client.microphone_executable() == str(executable)
        assert spawn.await_count == 2

    asyncio.run(run())


def build_audio_fixture(tmp_path: Path, define: str, fixture: str) -> Path:
    if sys.platform != "darwin" or shutil.which("xcrun") is None:
        pytest.skip("AVFoundation requires the macOS Swift SDK")
    else:
        pass
    sglive = Path(__file__).resolve().parents[1]
    source = tmp_path / "main.swift"
    source.write_bytes((sglive / "gateway" / "native_mic.swift").read_bytes())
    executable = tmp_path / "audio-fixture"
    subprocess.run(
        [
            "xcrun",
            "swiftc",
            f"-D{define}",
            "-target",
            f"{platform.machine()}-apple-macosx14.0",
            "-module-cache-path",
            str(tmp_path / "swift-module-cache"),
            str(source),
            str(sglive / "tests" / fixture),
            "-framework",
            "AVFoundation",
            "-o",
            str(executable),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=90,
    )
    return executable


def test_voice_processing_keeps_microphone_and_excludes_reference_channels(
    tmp_path: Path,
) -> None:
    """Voice-processed capture must preserve speech without mixing reference audio."""
    executable = build_audio_fixture(
        tmp_path, "NATIVE_MIC_CONVERTER_TEST", "native_mic_converter_fixture.swift"
    )
    result = subprocess.run(
        [str(executable)],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    levels = json.loads(result.stdout)
    assert all(case["frames"] > 0 for case in levels.values())
    assert levels["processed_microphone"]["channel_map"] == [0]
    assert 7_000 < levels["processed_microphone"]["peak"] < 10_000
    assert levels["reference_channels_only"]["peak"] == 0
    assert levels["raw_stereo_right"]["peak"] > 1_000


def test_native_speech_renders_in_order_and_never_replays_cancelled_audio(
    tmp_path: Path,
) -> None:
    """Render real buffers without opening an input or output device."""
    executable = build_audio_fixture(
        tmp_path, "NATIVE_PLAYBACK_TEST", "native_playback_fixture.swift"
    )
    stereo = {
        "type": "tts_audio",
        "speech_id": 1,
        "sample_rate": 24000,
        "channels": 2,
        "pcm": base64.b64encode(struct.pack("<hh", 8192, -16384) * 256).decode(),
    }
    following = {
        **stereo,
        "pcm": base64.b64encode(struct.pack("<hh", -8192, 16384) * 1024).decode(),
    }
    mono = {
        **stereo,
        "speech_id": 2,
        "sample_rate": 16000,
        "channels": 1,
        "pcm": base64.b64encode(struct.pack("<h", 16384) * 1024).decode(),
    }
    stop = json.dumps({"type": "tts_stop", "speech_id": 1})
    commands = [
        json.dumps(stereo),
        json.dumps(following),
        "render",
        "render",
        stop,
        json.dumps(following),
        "render",
        json.dumps(mono),
        stop,
        "render",
        json.dumps({"type": "tts_stop", "speech_id": 2}),
        json.dumps(mono),
        "render",
        json.dumps({**following, "speech_id": 3, "sample_rate": 44100}),
        "render",
    ]
    result = subprocess.run(
        [str(executable)],
        input="\n".join(commands) + "\n",
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    first, second, interrupted, replacement, stopped, resumed = (
        result.stdout.splitlines()
    )
    assert [float(value) for value in first.split()] == pytest.approx([0.25, -0.5])
    assert [float(value) for value in second.split()] == pytest.approx([-0.25, 0.5])
    assert interrupted == stopped == "idle"
    left, right = map(float, replacement.split())
    assert left > 0 and right > 0
    left, right = map(float, resumed.split())
    assert left < 0 and right > 0


@pytest.mark.skipif(
    sys.platform != "darwin" or shutil.which("xcrun") is None,
    reason="native_mic.swift requires the macOS Swift SDK",
)
def test_native_microphone_exits_cleanly_when_stderr_pipe_is_closed(
    tmp_path: Path,
) -> None:
    """Writing status to a closed stderr pipe must exit cleanly instead of aborting."""
    sglive = Path(__file__).resolve().parents[1]
    executable = tmp_path / "sglive-native-mic"
    subprocess.run(
        [
            "xcrun",
            "swiftc",
            "-target",
            f"{platform.machine()}-apple-macosx14.0",
            "-module-cache-path",
            str(tmp_path / "swift-module-cache"),
            str(sglive / "gateway" / "native_mic.swift"),
            "-framework",
            "AVFoundation",
            "-o",
            str(executable),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=90,
    )
    open_stderr = subprocess.run(
        [str(executable)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert open_stderr.returncode == 2
    assert open_stderr.stderr == "ERROR microphone helper has no usage description\n"

    read_descriptor, write_descriptor = os.pipe()
    os.close(read_descriptor)
    try:
        process = subprocess.Popen(
            [str(executable)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=write_descriptor,
        )
    finally:
        os.close(write_descriptor)
    try:
        assert process.wait(timeout=10) == 2
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        else:
            pass
