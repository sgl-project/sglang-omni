"""Deterministic tests for toggle-key voice input mode."""

from __future__ import annotations

import asyncio
import struct
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient
from gateway import server
from gateway.executor.tabs import Tabs
from gateway.session import routing
from gateway.session.gateway import Gateway
from gateway.session.speech import MAX_TOGGLE_RECORDING_BYTES, MIC_RATE
from gateway.voice_hotkey import DEFAULT_VOICE_HOTKEY
from patching import patch_all

FRAME_SAMPLES = 2048
FRAME_BYTES = FRAME_SAMPLES * 2
LOUD_FRAME = struct.pack(f"<{FRAME_SAMPLES}h", *([4000] * FRAME_SAMPLES))
QUIET_FRAME = struct.pack(f"<{FRAME_SAMPLES}h", *([100] * FRAME_SAMPLES))
SILENT_FRAME = b"\x00" * FRAME_BYTES


def make_gateway(monkeypatch: pytest.MonkeyPatch, *, desktop: bool = False) -> Gateway:
    patch_all(monkeypatch, "session", "DESKTOP", desktop)
    gateway = Gateway()
    gateway.voice_mode = "toggle"
    gateway.voice_hotkey = DEFAULT_VOICE_HOTKEY
    gateway.tabs = Tabs(
        [
            SimpleNamespace(
                url="https://example.com",
                foreground=lambda: 101,
                process_id=lambda target: 100,
            )
        ]
    )
    return gateway


def test_armed_idle_gates_loud_audio_and_front_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In toggle mode, audio received before the first hotkey press must be ignored."""

    async def run() -> None:
        gateway = make_gateway(monkeypatch)
        events: list[dict[str, object]] = []
        front_sent: list[dict[str, object]] = []

        async def record(event: dict[str, object]) -> None:
            events.append(event)

        async def record_front(event: dict[str, object]) -> None:
            front_sent.append(event)

        monkeypatch.setattr(gateway, "broadcast", record)
        monkeypatch.setattr(
            gateway, "transcribe", AsyncMock(return_value="should not run")
        )
        gateway.front = object()
        monkeypatch.setattr(gateway, "front_send", record_front)
        try:
            for _ in range(5):
                await gateway.on_mic(LOUD_FRAME)
            assert gateway.speech == []
            assert events == []
            assert front_sent == []
            assert gateway.transcribe.await_count == 0
        finally:
            await gateway.http.aclose()

    asyncio.run(run())


def test_silence_inside_toggle_recording_never_splits_utterance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ten seconds of silence inside a toggle utterance must still produce one ASR call."""

    async def run() -> None:
        gateway = make_gateway(monkeypatch)
        events: list[dict[str, object]] = []
        heard_audio: list[bytes] = []

        async def record(event: dict[str, object]) -> None:
            events.append(event)

        async def fake_transcribe(pcm: bytes, sample: str = "asr_ms") -> str:
            heard_audio.append(pcm)
            return ""

        monkeypatch.setattr(gateway, "broadcast", record)
        monkeypatch.setattr(gateway, "transcribe", fake_transcribe)
        try:
            await gateway.toggle_voice(True)
            await gateway.on_mic(LOUD_FRAME)
            silent_chunks = int(10.0 * MIC_RATE / FRAME_SAMPLES) + 1
            for _ in range(silent_chunks):
                await gateway.on_mic(SILENT_FRAME)
            await gateway.on_mic(LOUD_FRAME)
            assert gateway.toggle_recording is True
            assert heard_audio == []
            assert not any(event["type"] == "speech_stopped" for event in events)
            await gateway.toggle_voice(False)
            assert gateway.pending is not None
            await gateway.pending
            expected_bytes = (silent_chunks + 2) * FRAME_BYTES
            assert len(heard_audio) == 1
            assert len(heard_audio[0]) == expected_bytes
            assert events[0]["type"] == "speech_started"
            assert any(event["type"] == "speech_stopped" for event in events)
        finally:
            await gateway.http.aclose()

    asyncio.run(run())


@pytest.mark.parametrize(
    "frames",
    [
        pytest.param([], id="immediate-stop"),
        pytest.param([LOUD_FRAME[:1600]], id="too-short"),
        pytest.param([QUIET_FRAME] * 16, id="below-vad-rms"),
    ],
)
def test_short_or_silent_toggle_recording_is_discarded_without_asr(
    monkeypatch: pytest.MonkeyPatch, frames: list[bytes]
) -> None:
    """Empty, jittery, or noise-only recordings must not reach ASR."""

    async def run() -> None:
        gateway = make_gateway(monkeypatch)
        events: list[dict[str, object]] = []

        async def record(event: dict[str, object]) -> None:
            events.append(event)

        transcribe = AsyncMock(return_value="hallucination")
        monkeypatch.setattr(gateway, "broadcast", record)
        monkeypatch.setattr(gateway, "transcribe", transcribe)
        try:
            await gateway.toggle_voice(True)
            for frame in frames:
                await gateway.on_mic(frame)
            await gateway.toggle_voice(False)
            assert transcribe.await_count == 0
            assert gateway.toggle_recording is False
            assert [event["type"] for event in events] == [
                "speech_started",
                "speech_stopped",
                "ignored",
            ]
            assert events[-1]["reason"] == "no_speech"
        finally:
            await gateway.http.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("voiced", [True, False])
def test_toggle_recording_auto_stops_at_max_duration(
    monkeypatch: pytest.MonkeyPatch, voiced: bool
) -> None:
    """Recordings reaching MAX_TOGGLE_RECORDING_SECONDS stop automatically."""

    async def run() -> None:
        gateway = make_gateway(monkeypatch)
        events: list[dict[str, object]] = []
        heard_audio: list[bytes] = []

        async def record(event: dict[str, object]) -> None:
            events.append(event)

        async def fake_transcribe(pcm: bytes, sample: str = "asr_ms") -> str:
            heard_audio.append(pcm)
            return ""

        monkeypatch.setattr(gateway, "broadcast", record)
        monkeypatch.setattr(gateway, "transcribe", fake_transcribe)
        try:
            await gateway.toggle_voice(True)
            gateway.speech.append(b"\x00" * (MAX_TOGGLE_RECORDING_BYTES - FRAME_BYTES))
            gateway.toggle_recorded_bytes = MAX_TOGGLE_RECORDING_BYTES - FRAME_BYTES
            frame = LOUD_FRAME if voiced else SILENT_FRAME
            if voiced:
                gateway.toggle_voiced_bytes = FRAME_BYTES
            else:
                pass
            await gateway.on_mic(frame)
            assert gateway.toggle_recording is False
            await gateway.on_mic(LOUD_FRAME)
            assert gateway.speech == []
            if voiced:
                assert gateway.pending is not None
                await gateway.pending
                assert len(heard_audio) == 1
                assert len(heard_audio[0]) == MAX_TOGGLE_RECORDING_BYTES
            else:
                assert heard_audio == []
                assert any(
                    event["type"] == "ignored" and event.get("reason") == "no_speech"
                    for event in events
                )
        finally:
            await gateway.http.aclose()

    asyncio.run(run())


def test_escape_stop_discards_toggle_recording_without_asr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling with stop during recording discards audio and allows another turn."""

    async def run() -> None:
        gateway = make_gateway(monkeypatch)
        events: list[dict[str, object]] = []

        async def record(event: dict[str, object]) -> None:
            events.append(event)

        transcribe = AsyncMock(return_value="should not run")
        monkeypatch.setattr(gateway, "broadcast", record)
        monkeypatch.setattr(gateway, "transcribe", transcribe)
        try:
            await gateway.toggle_voice(True)
            await gateway.on_mic(LOUD_FRAME)
            await gateway.stop("key")
            assert transcribe.await_count == 0
            assert gateway.toggle_recording is False
            assert gateway.speech == []
            assert any(
                event["type"] == "stopped" and event["reason"] == "key"
                for event in events
            )
            await gateway.toggle_voice(True)
            assert gateway.toggle_recording is True
        finally:
            await gateway.http.aclose()

    asyncio.run(run())


def test_toggle_start_supersedes_autonomous_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Starting a new toggle recording stops an autonomous running task as superseded."""

    async def run() -> None:
        gateway = make_gateway(monkeypatch)
        events: list[dict[str, object]] = []

        async def record(event: dict[str, object]) -> None:
            events.append(event)

        async def busy_task() -> None:
            await asyncio.sleep(10)

        monkeypatch.setattr(gateway, "broadcast", record)
        gateway.task = asyncio.create_task(busy_task())
        try:
            await gateway.toggle_voice(True)
            assert gateway.toggle_recording is True
            assert gateway.task is None
            assert any(
                event["type"] == "stopped" and event["reason"] == "superseded"
                for event in events
            )
            assert events[-1]["type"] == "speech_started"
        finally:
            await gateway.http.aclose()

    asyncio.run(run())


def test_toggle_preserves_confirm_question_and_dictation_contexts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Toggle recording must not cancel pending confirmation, questions, or dictation."""

    async def run() -> None:
        gateway = make_gateway(monkeypatch)
        monkeypatch.setattr(gateway, "broadcast", AsyncMock())
        try:
            confirm = asyncio.get_running_loop().create_future()
            gateway.pending_confirm = confirm
            monkeypatch.setattr(gateway, "transcribe", AsyncMock(return_value="确认"))
            await gateway.toggle_voice(True)
            assert not confirm.done()
            await gateway.on_mic(LOUD_FRAME)
            await gateway.toggle_voice(False)
            assert gateway.pending is not None
            await gateway.pending
            assert confirm.done() and confirm.result() is True
            gateway.pending_confirm = None

            question = asyncio.get_running_loop().create_future()
            executor = SimpleNamespace(stopped=asyncio.Event(), may_act=asyncio.Event())
            task = asyncio.create_task(asyncio.sleep(10))
            gateway.executor = executor
            gateway.task = task
            gateway.question_id = 7
            gateway.pending_question = question
            gateway.question_owner = (executor, task)
            monkeypatch.setattr(gateway, "transcribe", AsyncMock(return_value="red"))
            await gateway.toggle_voice(True)
            assert gateway.pending_question is question and not question.done()
            await gateway.on_mic(LOUD_FRAME)
            await gateway.toggle_voice(False)
            assert gateway.pending is not None
            await gateway.pending
            assert question.done() and question.result() == "red"
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            gateway.task = None
            gateway.pending_question = None

            gateway.dictating = True
            monkeypatch.setattr(
                routing,
                "route_request",
                AsyncMock(return_value={"action": "ignore"}),
            )
            monkeypatch.setattr(gateway, "dictate", AsyncMock(return_value=True))
            monkeypatch.setattr(gateway, "transcribe", AsyncMock(return_value="hello"))
            await gateway.toggle_voice(True)
            assert gateway.dictating is True
            await gateway.on_mic(LOUD_FRAME)
            await gateway.toggle_voice(False)
            assert gateway.pending is not None
            await gateway.pending
            assert gateway.dictating is True
        finally:
            await gateway.http.aclose()

    asyncio.run(run())


def test_desktop_manual_recording_ignores_non_escape_input_until_task_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Manual recording tolerates non-Esc input until a task runs, and preserves target on own windows."""

    async def run() -> None:
        gateway = make_gateway(monkeypatch, desktop=True)
        foreground_window = 400
        window_pids = {200: 100, 300: 100, 400: 999, 500: 888, 600: 777}
        page = SimpleNamespace(
            foreground=lambda: foreground_window,
            process_id=lambda target: window_pids.get(target),
        )
        gateway.tabs = Tabs([page])
        gateway.bar = SimpleNamespace(process=SimpleNamespace(pid=999))
        gateway.client_process_id = 888
        stop_calls: list[str] = []

        async def fake_stop(reason: str, since: float | None = None) -> None:
            stop_calls.append(reason)
            gateway.toggle_recording = False

        monkeypatch.setattr(gateway, "stop", fake_stop)
        monkeypatch.setattr(gateway, "broadcast", AsyncMock())
        monkeypatch.setattr(gateway, "transcribe", AsyncMock(return_value=""))
        try:
            # First press while bar owns foreground must not latch onto bar window.
            await gateway.toggle_voice(True)
            assert gateway.input_target is None
            await gateway.toggle_voice(False)

            foreground_window = 200
            await gateway.toggle_voice(True)
            assert gateway.input_target == 200
            gateway.on_input(False)
            await asyncio.sleep(0)
            assert stop_calls == []
            assert gateway.toggle_recording is True

            foreground_window = 400
            await gateway.on_mic(LOUD_FRAME)
            await gateway.toggle_voice(False)
            assert gateway.input_target == 200
            if gateway.pending is not None:
                await gateway.pending
            else:
                pass

            await gateway.toggle_voice(True)
            foreground_window = 500
            await gateway.on_mic(LOUD_FRAME)
            await gateway.toggle_voice(False)
            assert gateway.input_target == 200
            if gateway.pending is not None:
                await gateway.pending
            else:
                pass

            # Clicking the web page stop button passes refresh_target=False so target stays 200.
            await gateway.toggle_voice(True)
            foreground_window = 600
            await gateway.on_mic(LOUD_FRAME)
            await gateway.toggle_voice(False, refresh_target=False)
            assert gateway.input_target == 200
            if gateway.pending is not None:
                await gateway.pending
            else:
                pass

            await gateway.toggle_voice(True)
            foreground_window = 300
            await gateway.on_mic(LOUD_FRAME)
            await gateway.toggle_voice(False)
            assert gateway.input_target == 300
            if gateway.pending is not None:
                await gateway.pending
            else:
                pass

            await gateway.toggle_voice(True)
            gateway.on_input(True)
            await asyncio.sleep(0)
            assert stop_calls == ["key"]

            stop_calls.clear()
            await gateway.toggle_voice(True)
            task = asyncio.create_task(asyncio.sleep(10))
            gateway.task = task
            gateway.on_input(False)
            await asyncio.sleep(0)
            assert stop_calls == ["user input"]
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        finally:
            await gateway.http.aclose()

    asyncio.run(run())


def test_start_text_empty_frame_cancel_and_tts_interrupt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reset toggle state on start_text, emit speech_stopped on empty-frame cancel, and cancel TTS."""

    async def run() -> None:
        gateway = make_gateway(monkeypatch)
        events: list[dict[str, object]] = []

        async def record(event: dict[str, object]) -> None:
            events.append(event)

        monkeypatch.setattr(gateway, "broadcast", record)
        tts = SimpleNamespace(cancel=AsyncMock())
        gateway.tts = tts
        try:
            # Mode switch before any PCM frame arrives must still broadcast speech_stopped.
            await gateway.toggle_voice(True)
            assert gateway.toggle_recording is True and gateway.speech == []
            await gateway.set_voice_mode("vad")
            assert gateway.toggle_recording is False
            assert any(event["type"] == "speech_stopped" for event in events)

            events.clear()
            await gateway.set_voice_mode("toggle")
            await gateway.toggle_voice(True)
            await gateway.hold_microphone(True)
            assert gateway.toggle_recording is False
            assert any(event["type"] == "speech_stopped" for event in events)
            await gateway.hold_microphone(False)

            # Typing a command while toggle recording resets state and emits speech_stopped.
            events.clear()
            await gateway.toggle_voice(True)
            await gateway.on_mic(LOUD_FRAME)
            gateway.start_text("open mail", 0.0)
            await asyncio.sleep(0)
            assert gateway.toggle_recording is False
            assert gateway.toggle_recorded_bytes == 0
            assert gateway.toggle_voiced_bytes == 0
            assert any(event["type"] == "speech_stopped" for event in events)
            if gateway.pending is not None:
                gateway.pending.cancel()
                await asyncio.gather(gateway.pending, return_exceptions=True)
                gateway.pending = None
            else:
                pass

            # Pending route without an active task still cancels leftover TTS on new toggle press.
            tts.cancel.reset_mock()
            gateway.pending = asyncio.create_task(asyncio.sleep(10))
            await gateway.toggle_voice(True)
            tts.cancel.assert_awaited_once_with(
                "speech_started", stop_queued_audio=True
            )
        finally:
            await gateway.http.aclose()

    asyncio.run(run())


def test_dictation_rapid_toggle_carries_pending_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Starting the next dictation utterance preserves audio still being transcribed."""

    async def run() -> None:
        gateway = make_gateway(monkeypatch)
        gateway.dictating = True
        captured: list[tuple[bytes, int]] = []

        async def fake_handle(
            utterance: str | bytes,
            since: float | None,
            final: asyncio.Event,
            carried_bytes: int = 0,
            *,
            question_id: int | None = None,
            request_id: str | None = None,
        ) -> None:
            if isinstance(utterance, bytes):
                captured.append((utterance, carried_bytes))
            else:
                pass
            await asyncio.sleep(10)

        monkeypatch.setattr(gateway, "broadcast", AsyncMock())
        monkeypatch.setattr(gateway, "handle_utterance", fake_handle)
        try:
            await gateway.toggle_voice(True)
            await gateway.on_mic(LOUD_FRAME)
            await gateway.toggle_voice(False)
            await asyncio.sleep(0)
            assert len(captured) == 1

            await gateway.toggle_voice(True)
            assert gateway.carried_bytes == FRAME_BYTES
            await gateway.on_mic(LOUD_FRAME)
            await gateway.toggle_voice(False)
            await asyncio.sleep(0)
            assert captured[-1] == (LOUD_FRAME + LOUD_FRAME, FRAME_BYTES)
            if gateway.pending is not None:
                gateway.pending.cancel()
                await asyncio.gather(gateway.pending, return_exceptions=True)
            else:
                pass
        finally:
            await gateway.http.aclose()

    asyncio.run(run())


def test_runtime_mode_switch_and_supervised_mic_flush(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Switching modes clears state; bar toggle_mic flushes while raw mic_state(False) discards."""

    async def run() -> None:
        gateway = make_gateway(monkeypatch, desktop=True)
        monitor = SimpleNamespace(hotkey_enabled=False)
        gateway.hotkey_listener = monitor
        gateway.tabs = Tabs(
            [
                SimpleNamespace(
                    monitor=monitor,
                    foreground=lambda: 1,
                    process_id=lambda target: 100,
                )
            ]
        )
        events: list[dict[str, object]] = []
        heard_audio: list[bytes] = []

        async def record(event: dict[str, object]) -> None:
            events.append(event)

        async def fake_transcribe(pcm: bytes, sample: str = "asr_ms") -> str:
            heard_audio.append(pcm)
            return ""

        monkeypatch.setattr(gateway, "broadcast", record)
        monkeypatch.setattr(gateway, "transcribe", fake_transcribe)
        try:
            await gateway.set_voice_mode("toggle")
            assert monitor.hotkey_enabled is True
            await gateway.toggle_voice(True)
            await gateway.on_mic(LOUD_FRAME)
            await gateway.set_voice_mode("vad")
            assert monitor.hotkey_enabled is False
            assert gateway.toggle_recording is False
            assert gateway.speech == []
            assert events[-1] == {
                "type": "voice_mode",
                "mode": "vad",
                "hotkey": DEFAULT_VOICE_HOTKEY,
            }

            await gateway.set_voice_mode("toggle")
            gateway.desktop_connected = True
            gateway.clients.add(Mock())
            await gateway.handle_bar_command("toggle_mic")
            assert gateway.start_toggle_on_mic_active is True
            await gateway.receive_mic_state({"active": True, "pending": False})
            assert gateway.toggle_recording is True
            await gateway.on_mic(LOUD_FRAME)
            await gateway.handle_bar_command("toggle_mic")
            assert gateway.pending is not None
            await gateway.pending
            assert len(heard_audio) == 1
            await gateway.receive_mic_state({"active": False, "pending": False})

            # Raw mic_state(False) from pagehide or close must discard without calling ASR.
            heard_audio.clear()
            await gateway.receive_mic_state({"active": True, "pending": False})
            await gateway.toggle_voice(True)
            await gateway.on_mic(LOUD_FRAME)
            await gateway.receive_mic_state({"active": False, "pending": False})
            assert heard_audio == []
            assert gateway.toggle_recording is False
        finally:
            await gateway.http.aclose()

    asyncio.run(run())


def test_websocket_ready_stays_sparse_in_default_vad_and_carries_toggle_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default VAD ready payload stays exact; non-default settings include mode and hotkey."""
    monkeypatch.setattr(server, "CLIENT", False)
    monkeypatch.setattr(server, "DESKTOP", False)
    gateway = Gateway()
    monkeypatch.setattr(server, "gateway", gateway)
    monkeypatch.setattr(server, "warm_up", AsyncMock())
    fake_page = SimpleNamespace(url="https://example.com", on=Mock())
    fake_browser = SimpleNamespace(
        new_context=AsyncMock(
            return_value=SimpleNamespace(
                pages=[fake_page],
                new_page=AsyncMock(return_value=fake_page),
                close=AsyncMock(),
            )
        )
    )
    fake_playwright = SimpleNamespace(
        chromium=SimpleNamespace(launch=AsyncMock(return_value=fake_browser)),
        stop=AsyncMock(),
    )
    fake_page.goto = AsyncMock()
    fake_page.bring_to_front = AsyncMock()
    fake_context = fake_browser.new_context.return_value
    fake_context.on = Mock()
    monkeypatch.setattr(
        server,
        "async_playwright",
        lambda: SimpleNamespace(start=AsyncMock(return_value=fake_playwright)),
    )
    monkeypatch.setattr(gateway, "frame_loop", AsyncMock())

    with TestClient(server.app) as client:
        with client.websocket_connect("/ws") as socket:
            assert socket.receive_json() == {"type": "ready", "screen": "browser"}
            socket.send_json({"type": "voice_mode", "mode": "toggle"})
            assert socket.receive_json() == {
                "type": "voice_mode",
                "mode": "toggle",
                "hotkey": DEFAULT_VOICE_HOTKEY,
            }
            socket.send_json({"type": "voice_toggle", "recording": True})
            assert socket.receive_json() == {"type": "speech_started"}
            socket.send_json({"type": "voice_toggle", "recording": False})
            assert socket.receive_json() == {"type": "speech_stopped"}
            assert socket.receive_json() == {
                "type": "ignored",
                "text": "",
                "reason": "no_speech",
            }
        with client.websocket_connect("/ws") as socket:
            assert socket.receive_json() == {
                "type": "ready",
                "screen": "browser",
                "voice_mode": "toggle",
                "voice_hotkey": DEFAULT_VOICE_HOTKEY,
            }
