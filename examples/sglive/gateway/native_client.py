"""Connect macOS controls and microphone capture without a browser window."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import os
import platform
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit

from gateway.child_process import child_options
from gateway.config import settings
from websockets.exceptions import ConnectionClosed
from websockets.legacy.client import WebSocketClientProtocol, connect

logger = logging.getLogger(__name__)

PCM_FRAME_BYTES = 4096
# Note (Zihao Wang): keep at most 4 MiB of PCM while the built-in component compiles.
MAX_PENDING_SPEECH_CHUNKS = 1024
# Note (Zihao Wang): a cold Swift module cache can outlast the connection deadline.
PLAYBACK_BUILD_SECONDS = 90
STARTUP_SECONDS = 30
STOP_SECONDS = 2
NATIVE_CAPTURE_HELPER = settings.native_capture_helper
NATIVE_MIC_VOICE_PROCESSING = settings.native_mic_voice_processing


class NativeDesktopClient:
    def __init__(
        self, url: str, headers: dict[str, str] | None = None, *, chinese: bool = False
    ) -> None:
        address = urlsplit(url)
        if address.scheme != "ws" or address.hostname not in (
            "127.0.0.1",
            "localhost",
            "::1",
        ):
            raise ValueError("The native client requires a loopback WebSocket URL")
        self.url = url
        self.connection_options = {"extra_headers": headers} if headers else {}
        self.chinese = chinese
        self.socket: WebSocketClientProtocol | None = None
        self.process: asyncio.subprocess.Process | None = None
        self.reader: asyncio.Task[None] | None = None
        self.status_reader: asyncio.Task[None] | None = None
        self.transition: asyncio.Task[None] | None = None
        self.failure_cleanup: asyncio.Task[None] | None = None
        self.capture_lock = asyncio.Lock()
        self.audio_build_lock = asyncio.Lock()
        self.ready: asyncio.Future[None] | None = None
        self.capture_error: str | None = None
        self.audio_ready = asyncio.Event()
        self.capture_stopped = asyncio.Event()
        self.mic_active = False
        self.stopping = False
        self.closing = False
        self.helper_protocol = False
        self.capture_started = False

    async def report_mic(self, active: bool, message: str = "") -> None:
        if self.socket is not None:
            await self.socket.send(
                json.dumps(
                    {
                        "type": "mic_state",
                        "active": active,
                        "pending": False,
                        "message": message,
                    }
                )
            )

    async def helper_request(
        self, request_id: str, method: str, params: dict[str, str | int]
    ) -> None:
        if self.process is None or self.process.stdin is None:
            raise RuntimeError("Native microphone helper is unavailable")
        self.process.stdin.write(
            (
                json.dumps({"id": request_id, "method": method, "params": params})
                + "\n"
            ).encode()
        )
        await self.process.stdin.drain()

    async def microphone_executable(self) -> str:
        configured = NATIVE_CAPTURE_HELPER
        if configured:
            self.helper_protocol = True
            return configured
        self.helper_protocol = False
        # Voxt's build puts it here, signed with the app.
        async with self.audio_build_lock:
            return await self.builtin_audio_executable()

    async def builtin_audio_executable(self) -> str:
        built = Path(__file__).with_name("sglive-native-mic")
        source = Path(__file__).with_name("native_mic.swift")
        if built.is_file() and (not settings.tts_base_url or not source.is_file()):
            return str(built)
        else:
            pass
        manifest = source.with_suffix(".plist")
        cache = Path(tempfile.gettempdir()) / "sglive-native-mic"
        cache.mkdir(parents=True, exist_ok=True)
        # Note (Zihao Wang): a capture-only build ignores --playback and opens the mic.
        executable = cache / (
            "sglive-native-audio" if settings.tts_base_url else "sglive-native-mic"
        )
        if executable.is_file() and executable.stat().st_mtime >= max(
            source.stat().st_mtime, manifest.stat().st_mtime
        ):
            return str(executable)
        compiler = shutil.which("swiftc")
        if compiler is None:
            raise RuntimeError(
                "未找到原生麦克风组件；仍可输入文字指令。"
                if self.chinese
                else "The microphone component was not found. You can still type."
            )
        staged = cache / f".sglive-native-mic.{os.getpid()}.{uuid.uuid4().hex}"
        build = await asyncio.create_subprocess_exec(
            compiler,
            str(source),
            "-target",
            f"{platform.machine()}-apple-macosx14.0",
            "-module-cache-path",
            str(cache / "module-cache"),
            "-framework",
            "AVFoundation",
            "-o",
            str(staged),
            "-Xlinker",
            "-sectcreate",
            "-Xlinker",
            "__TEXT",
            "-Xlinker",
            "__info_plist",
            "-Xlinker",
            str(manifest),
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
            **child_options(),
        )
        try:
            try:
                timeout = (
                    PLAYBACK_BUILD_SECONDS if settings.tts_base_url else STARTUP_SECONDS
                )
                await asyncio.wait_for(build.communicate(), timeout)
            except (TimeoutError, asyncio.CancelledError):
                if build.returncode is None:
                    try:
                        build.kill()
                    except ProcessLookupError:
                        pass
                    await build.wait()
                raise
            if build.returncode:
                raise RuntimeError(
                    "原生麦克风组件无法启动；仍可输入文字指令。"
                    if self.chinese
                    else "The microphone component could not start. You can still type."
                )
            os.replace(staged, executable)
        finally:
            staged.unlink(missing_ok=True)
        return str(executable)

    async def send_pcm(self, pcm: bytes) -> None:
        await self.audio_ready.wait()
        if self.mic_active and self.socket is not None:
            await self.socket.send(pcm)

    async def read_helper(self) -> None:
        process = self.process
        assert process is not None and process.stdout is not None
        pending_pcm = bytearray()
        try:
            async for line in process.stdout:
                event = json.loads(line)
                if not isinstance(event, dict):
                    raise ValueError("Invalid native microphone message")
                params = event.get("params") or {}
                if event.get("method") == "capture.started":
                    if self.ready is not None and not self.ready.done():
                        self.ready.set_result(None)
                elif event.get("method") == "capture.pcm" and isinstance(params, dict):
                    encoded = params.get("data")
                    if not isinstance(encoded, str):
                        raise ValueError("Invalid microphone audio")
                    pending_pcm.extend(base64.b64decode(encoded, validate=True))
                    while len(pending_pcm) >= PCM_FRAME_BYTES:
                        await self.send_pcm(bytes(pending_pcm[:PCM_FRAME_BYTES]))
                        pending_pcm = pending_pcm[PCM_FRAME_BYTES:]
                elif event.get("id") == "capture":
                    self.capture_stopped.set()
                    error = event.get("error")
                    if isinstance(error, dict):
                        disconnected = (
                            "麦克风已断开。"
                            if self.chinese
                            else "The microphone was disconnected."
                        )
                        raise RuntimeError(str(error.get("message", disconnected)))
                    elif not self.stopping:
                        raise RuntimeError(
                            "麦克风已停止，请重新开启监听。"
                            if self.chinese
                            else "The microphone stopped. Turn it on again."
                        )
                else:
                    pass
        except (ValueError, binascii.Error, RuntimeError, ConnectionClosed) as exc:
            await self.capture_failed(str(exc))
        finally:
            if not self.stopping:
                await self.capture_failed(
                    "麦克风已断开，请检查设备与系统麦克风权限。"
                    if self.chinese
                    else "The microphone was disconnected. Check the device and the microphone permission in System Settings."
                )

    async def read_audio(self) -> None:
        process = self.process
        assert process is not None and process.stdout is not None
        try:
            while True:
                await self.send_pcm(await process.stdout.readexactly(PCM_FRAME_BYTES))
        except asyncio.IncompleteReadError:
            if not self.stopping:
                await self.capture_failed(
                    "麦克风已断开，请检查设备与系统麦克风权限。"
                    if self.chinese
                    else "The microphone was disconnected. Check the device and the microphone permission in System Settings."
                )
        except ConnectionClosed:
            # Note (Jinyan): The session's final cleanup owns capture after disconnect.
            pass

    async def read_status(self) -> None:
        process = self.process
        assert process is not None and process.stderr is not None
        async for line in process.stderr:
            message = line.decode(errors="replace").strip()
            if message == "READY":
                if self.ready is not None and not self.ready.done():
                    self.ready.set_result(None)
            elif message.startswith("ERROR ") and not self.stopping:
                echo_failed = (
                    "麦克风回声消除无法启动，请检查输入输出设备；仍可输入文字指令。"
                    if self.chinese
                    else "Echo cancellation could not start. Check the input and output devices. You can still type."
                )
                await self.capture_failed(
                    echo_failed
                    if message == "ERROR voice processing unavailable"
                    else message.removeprefix("ERROR ")
                )
        if not self.stopping and self.ready is not None and not self.ready.done():
            await self.capture_failed(
                "无法打开麦克风，请检查系统麦克风权限。"
                if self.chinese
                else "The microphone could not be opened. Check its permission in System Settings."
            )

    async def finish_capture_failure(
        self, failed_process: asyncio.subprocess.Process, message: str
    ) -> None:
        try:
            async with self.capture_lock:
                if self.process is not failed_process:
                    return
                await self.tear_down_capture()
                if self.closing:
                    return
                try:
                    await self.report_mic(False, message[:160])
                except ConnectionClosed:
                    # Note (Jinyan): A disconnected session cannot receive capture errors.
                    pass
        finally:
            if self.failure_cleanup is asyncio.current_task():
                self.failure_cleanup = None

    async def capture_failed(self, message: str) -> None:
        if self.capture_error is None:
            self.capture_error = message
        if self.mic_active and not self.stopping:
            failed_process = self.process
            self.stopping = True
            self.mic_active = False
            self.capture_started = False
            if failed_process is not None:
                self.failure_cleanup = asyncio.create_task(
                    self.finish_capture_failure(failed_process, message)
                )
            return
        if (
            not self.stopping
            and self.process is not None
            and self.process.returncode is None
        ):
            try:
                self.process.terminate()
            except ProcessLookupError:
                # Note (Jinyan): The helper can exit before its status reaches the loop.
                pass
        if self.ready is not None and not self.ready.done():
            self.ready.set_exception(RuntimeError(message))

    async def start_capture(self) -> None:
        self.capture_error = None
        executable = await self.microphone_executable()
        self.stopping = False
        self.capture_started = False
        self.audio_ready.clear()
        self.capture_stopped.clear()
        self.ready = asyncio.get_running_loop().create_future()
        arguments = (
            []
            if self.helper_protocol or NATIVE_MIC_VOICE_PROCESSING
            else ["--no-voice-processing"]
        )
        self.process = await asyncio.create_subprocess_exec(
            executable,
            *arguments,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=(
                asyncio.subprocess.DEVNULL
                if self.helper_protocol
                else asyncio.subprocess.PIPE
            ),
            **child_options(),
        )
        if self.helper_protocol:
            await self.helper_request(
                "hello", "helper.hello", {"protocol": 1, "app": "SGLive"}
            )
            assert self.process.stdout is not None
            hello = json.loads(
                await asyncio.wait_for(self.process.stdout.readline(), 5)
            )
            if not isinstance(hello, dict) or "error" in hello:
                raise RuntimeError(
                    "原生麦克风组件连接失败。"
                    if self.chinese
                    else "Could not connect to the microphone component."
                )
            self.reader = asyncio.create_task(self.read_helper())
            await self.helper_request(
                "capture",
                "capture.start",
                {"sampleRate": 16000, "frameMs": 128, "levelHz": 1},
            )
            self.capture_started = True
        else:
            self.status_reader = asyncio.create_task(self.read_status())
            self.reader = asyncio.create_task(self.read_audio())
        await asyncio.wait_for(asyncio.shield(self.ready), STARTUP_SECONDS)
        if self.capture_error is not None:
            raise RuntimeError(self.capture_error)
        if self.process.returncode is not None:
            raise RuntimeError(
                "麦克风已断开，请重新开启监听。"
                if self.chinese
                else "The microphone was disconnected. Turn it on again."
            )

    async def wait_or_kill(self, process: asyncio.subprocess.Process) -> None:
        try:
            await asyncio.wait_for(process.wait(), STOP_SECONDS)
        except TimeoutError:
            try:
                process.kill()
            except ProcessLookupError:
                # Note (Jinyan): Exit may race with the shutdown timeout.
                pass
            await process.wait()

    async def tear_down_capture(self) -> None:
        self.stopping = True
        self.mic_active = False
        self.audio_ready.set()
        process = self.process
        capture_started = self.capture_started
        self.capture_started = False
        try:
            if process is not None and process.returncode is None:
                if (
                    self.helper_protocol
                    and capture_started
                    and self.reader is not None
                    and not self.reader.done()
                ):
                    try:
                        await self.helper_request(
                            "stop", "capture.stop", {"job": "capture"}
                        )
                        await asyncio.wait_for(
                            self.capture_stopped.wait(), STOP_SECONDS
                        )
                        await self.helper_request("shutdown", "helper.shutdown", {})
                    except (BrokenPipeError, ConnectionResetError, TimeoutError):
                        try:
                            process.terminate()
                        except ProcessLookupError:
                            pass
                else:
                    try:
                        process.terminate()
                    except ProcessLookupError:
                        pass
        except asyncio.CancelledError:
            # Note (Jinyan): Bar loss can cancel mute before the helper acknowledges stop.
            if process is not None and process.returncode is None:
                try:
                    process.terminate()
                except ProcessLookupError:
                    # Note (Jinyan): An already-exited helper still needs to be reaped.
                    pass
            raise
        finally:
            if process is not None:
                ending = asyncio.create_task(self.wait_or_kill(process))
                try:
                    await asyncio.shield(ending)
                except asyncio.CancelledError:
                    # The gateway ends while the microphone does; one that hangs must not outlive it.
                    await ending
                    raise
            for task in (self.reader, self.status_reader):
                if task is not None:
                    task.cancel()
            await asyncio.gather(
                *(
                    task
                    for task in (self.reader, self.status_reader)
                    if task is not None
                ),
                return_exceptions=True,
            )
            if self.ready is not None:
                if not self.ready.done():
                    self.ready.cancel()
                elif not self.ready.cancelled():
                    self.ready.exception()
            self.process = None
            self.reader = self.status_reader = None

    async def cancel_failure_cleanup(self) -> None:
        cleanup = self.failure_cleanup
        if cleanup is not None and cleanup is not asyncio.current_task():
            if not cleanup.done():
                cleanup.cancel()
            await asyncio.gather(cleanup, return_exceptions=True)
            if self.failure_cleanup is cleanup:
                self.failure_cleanup = None

    async def stop_capture(self) -> None:
        await self.cancel_failure_cleanup()
        async with self.capture_lock:
            await self.cancel_failure_cleanup()
            await self.tear_down_capture()

    async def set_microphone(self, active: bool) -> None:
        async with self.capture_lock:
            try:
                await self.tear_down_capture()
                if active:
                    await self.start_capture()
                    self.mic_active = True
                    await self.report_mic(True)
                    self.audio_ready.set()
                else:
                    await self.report_mic(False)
            except ConnectionClosed:
                await self.tear_down_capture()
            except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
                await self.tear_down_capture()
                timed_out = (
                    "麦克风启动超时，请检查系统麦克风权限后重试。"
                    if self.chinese
                    else "The microphone took too long to start. Check its permission in System Settings and try again."
                )
                message = timed_out if isinstance(exc, TimeoutError) else str(exc)
                try:
                    await self.report_mic(False, message[:160])
                except ConnectionClosed:
                    # A disconnected session cannot receive capture errors.
                    pass

    async def play_replies(self, replies: asyncio.Queue[str]) -> None:
        """Keep the first Swift build and output backpressure off the control socket."""
        playback: asyncio.subprocess.Process | None = None
        try:
            async with self.audio_build_lock:
                executable = await self.builtin_audio_executable()
            playback = await asyncio.create_subprocess_exec(
                executable,
                "--playback",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.DEVNULL,
                env=child_options().get("env"),
            )
            assert playback.stdin is not None
            while True:
                message = await replies.get()
                playback.stdin.write((message + "\n").encode())
                async with asyncio.timeout(STOP_SECONDS):
                    await playback.stdin.drain()
        except (OSError, RuntimeError, TimeoutError) as error:
            logger.warning(f"Native voice replies unavailable: {error!r}")
        finally:
            if playback is not None:
                try:
                    playback.terminate()
                except ProcessLookupError:
                    pass
                # Note (Zihao Wang): closing the bar may race with a failed write.
                reaper = asyncio.create_task(self.wait_or_kill(playback))
                try:
                    await asyncio.shield(reaper)
                except asyncio.CancelledError:
                    await reaper
                    raise
            else:
                pass

    async def run(self) -> None:
        self.closing = False
        deadline = time.monotonic() + STARTUP_SECONDS
        replies: asyncio.Queue[str] = asyncio.Queue(MAX_PENDING_SPEECH_CHUNKS)
        latest_speech_id = 0
        playback = (
            asyncio.create_task(self.play_replies(replies))
            if settings.tts_base_url
            else None
        )
        try:
            while True:
                try:
                    self.socket = await connect(
                        self.url, max_size=None, **self.connection_options
                    )
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise RuntimeError(
                            "The native desktop session could not connect"
                        )
                    await asyncio.sleep(0.1)
            async for message in self.socket:
                if not isinstance(message, str):
                    continue
                event = json.loads(message)
                if event.get("type") == "mic_control":
                    if self.transition is not None:
                        await self.transition
                    cleanup = self.failure_cleanup
                    if cleanup is not None:
                        try:
                            await cleanup
                        except asyncio.CancelledError:
                            current = asyncio.current_task()
                            if current is not None and current.cancelling():
                                raise
                    self.transition = asyncio.create_task(
                        self.set_microphone(event.get("active") is True)
                    )
                elif (
                    playback is not None
                    and not playback.done()
                    and not playback.cancelling()
                    and event.get("type") in ("tts_audio", "tts_stop", "stopped")
                ):
                    speech_id = event.get("speech_id", latest_speech_id)
                    if type(speech_id) is not int or speech_id < latest_speech_id:
                        continue
                    elif event["type"] != "tts_audio" or speech_id > latest_speech_id:
                        # Note (Zihao Wang): never start a cancelled reply after a slow first build.
                        while not replies.empty():
                            replies.get_nowait()
                        latest_speech_id = speech_id
                        if event["type"] == "stopped":
                            message = json.dumps(
                                {"type": "tts_stop", "speech_id": speech_id}
                            )
                        else:
                            pass
                    else:
                        pass
                    if replies.full():
                        logger.warning(
                            "Native playback fell behind, disabling voice replies"
                        )
                        playback.cancel()
                    else:
                        replies.put_nowait(message)
                elif event.get("type") == "session_end" or (
                    event.get("type") == "session_state"
                    and event.get("native_controls") is False
                ):
                    break
                else:
                    pass
        except ConnectionClosed:
            # Note (Jinyan): Normal disconnects use the same final capture cleanup.
            pass
        finally:
            self.closing = True
            self.stopping = True
            if playback is not None and not playback.cancelling():
                playback.cancel()
            else:
                pass
            if self.failure_cleanup is not None and not self.failure_cleanup.done():
                self.failure_cleanup.cancel()
            if self.transition is not None:
                # Note (Jinyan): Pending startup must not outlive capture cleanup.
                self.transition.cancel()
                await asyncio.gather(self.transition, return_exceptions=True)
            await self.stop_capture()
            if self.socket is not None:
                await self.socket.close()
            self.socket = None
            if playback is not None:
                await asyncio.gather(playback, return_exceptions=True)
            else:
                pass
