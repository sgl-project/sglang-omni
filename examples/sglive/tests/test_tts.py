"""Speech request, playback, and interruption behavior across the SGLive gateway."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import unittest
from array import array
from collections.abc import AsyncIterator
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest
from fastapi import WebSocket
from gateway import server
from gateway.bar.state import BarProcess
from gateway.browser_sender import EVENT_HIGH_WATER, BrowserSender
from gateway.config import from_command_line
from gateway.executor.executor import ActionPermission
from gateway.session import bar_control as bar_control_module
from gateway.session import gateway as gateway_module
from gateway.session import speech as speech_module
from gateway.session import tts as tts_module
from gateway.session.front import REQUEST_ID
from gateway.session.memory import EventKind
from gateway.session.routing import WaitingRequest
from gateway.session.tts import (
    InterruptedSpeech,
    SpeechConfig,
    SpeechSynthesizer,
    build_speech_request_body,
    estimate_heard_prefix,
    parse_pcm_headers,
    speech_text_for_event,
)

SPEECH_URL = "http://speech.test/v1"


def test_voice_cloning_reference_is_optional_and_can_omit_the_transcript() -> None:
    voice = SpeechConfig(base_url=SPEECH_URL, model="custom", voice="speaker")
    assert "references" not in build_speech_request_body(voice, "Hello")
    clone = SpeechConfig(
        base_url=SPEECH_URL, model="clone", voice="default", reference_audio="ref.wav"
    )
    assert build_speech_request_body(clone, "Hello")["references"] == [
        {"audio_path": "ref.wav"}
    ]


@pytest.mark.parametrize(
    "headers",
    [
        {"X-Sample-Rate": "0"},
        {"X-Channels": "-1"},
        {"X-Bit-Depth": "24"},
        {"X-Sample-Rate": "16k"},
        {"X-Channels": "1.5"},
        {"X-Bit-Depth": ""},
    ],
)
def test_invalid_pcm_never_reaches_playback(headers: dict[str, str]) -> None:
    with pytest.raises(ValueError):
        parse_pcm_headers(httpx.Headers(headers))


@pytest.mark.parametrize(
    "event",
    [
        {"type": "done", "status": "failed", "answer": "Internal error"},
        {"type": "done", "status": "stuck", "answer": "Retry limit"},
        {"type": "done", "answer": "  Stuck: no effect"},
        {
            "type": "done",
            "answer": "The model gave no usable step. Say it again, or choose another model.",
        },
        {
            "type": "done",
            "answer": "The action limit was reached before the task was completed.",
        },
        {"type": "done", "answer": "The model stopped without completing the task."},
        {"type": "done", "answer": 123},
        {"type": "done", "answer": "  "},
        {"type": "assistant_message", "kind": "question", "text": " "},
        {"type": "assistant_message", "kind": "progress", "text": None},
        {
            "type": "assistant_message",
            "kind": "progress",
            "requested": True,
            "side_answer": True,
            "text": "Yes.",
        },
        {"type": "assistant_message", "kind": "internal", "text": "Thinking"},
        {"type": "confirm_request", "action": {}},
        {"type": "front_text", "text": "Already spoken"},
        {"type": "error", "message": "Service unavailable"},
    ],
)
def test_only_user_facing_text_is_spoken(event: dict[str, object]) -> None:
    assert speech_text_for_event(event) is None


@pytest.mark.parametrize(
    ("action", "prompt"),
    [
        (
            {"action": "click", "target": "Send"},
            "Please confirm: click Send. Say yes or cancel.",
        ),
        (
            {"action": "click", "target": "Pay", "again": True},
            "This action already ran before. Please confirm: click Pay. Say yes or cancel.",
        ),
        (
            {"action": "key", "key": "Enter", "label": "提交"},
            "请确认：按下 Enter。请说确认或取消。",
        ),
        (
            {"action": "type", "text": "好的", "again": True},
            "这一步之前已经执行过。请确认：输入 好的。请说确认或取消。",
        ),
    ],
)
def test_confirmation_uses_the_action_language_and_repeat_warning(
    action: dict[str, object], prompt: str
) -> None:
    event: dict[str, object] = {"type": "confirm_request", "action": action}
    assert speech_text_for_event(event) == ("confirm", prompt)


@pytest.mark.parametrize(
    ("text", "played_seconds", "total_seconds", "expected"),
    [
        ("Hello", 0.0, 1.0, ""),
        ("你好世界", 1.5, 3.0, "你好"),
        ("Hello world!", 0.75, 1.0, "Hello"),
        ("Hello", 0.5, 1.0, "He"),
        ("All done.", 1.0, 1.0, "All done."),
        ("请打开这个文件", 1.0, None, "请打开这"),
        ("请打开这个文件看看。", 2.0, None, "请打开这个文件看看"),
        ("Ready to start now", 1.0, None, "Ready to start"),
        ("你好 OK!", 0.55, None, "你好"),
        ("你好", 20.0, None, "你"),
        ("好", 1.0, None, ""),
    ],
)
def test_heard_prefix_respects_playback_and_word_boundaries(
    text: str, played_seconds: float, total_seconds: float | None, expected: str
) -> None:
    assert estimate_heard_prefix(text, played_seconds, total_seconds) == expected


class PcmStream(httpx.AsyncByteStream):
    """Deliver arbitrary fragments and optionally hold the response open for barge-in."""

    def __init__(self, *chunks: bytes, pause: bool = False) -> None:
        self.chunks: tuple[bytes, ...] = chunks
        self.pause: bool = pause
        self.paused: asyncio.Event = asyncio.Event()
        self.closed: bool = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self.chunks:
            yield chunk
        if self.pause:
            self.paused.set()
            await asyncio.Event().wait()
        else:
            pass

    async def aclose(self) -> None:
        self.closed = True


class GatewaySpeechTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.requests: list[httpx.Request] = []
        self.events: list[dict[str, object]] = []
        self.response: httpx.Response = httpx.Response(200, content=bytes(48000))
        self.elapsed_seconds: float = 0.0
        self.enterContext(patch.dict(os.environ, TTS_API_KEY="speech-only"))
        self.session_log: Path = (
            Path(self.enterContext(TemporaryDirectory())) / "session.jsonl"
        )
        self.enterContext(
            patch.multiple(
                gateway_module,
                DESKTOP=False,
                DUMP_DIR=None,
                LISTEN_AHEAD=False,
                SESSION_LOG=self.session_log,
                TTS_BASE_URL=SPEECH_URL,
                TTS_MODEL="clone",
                TTS_VOICE="speaker",
                TTS_REF_AUDIO="voice.wav",
                TTS_REF_TEXT="Hello",
            )
        )
        self.enterContext(
            patch.multiple(
                server,
                DESKTOP=False,
                FRONT_WS="",
            )
        )
        client = httpx.AsyncClient(transport=httpx.MockTransport(self.respond))
        self.addAsyncCleanup(client.aclose)
        with patch.object(gateway_module, "ModelClient", return_value=client):
            self.gateway: gateway_module.Gateway = gateway_module.Gateway()
        assert self.gateway.tts is not None
        self.synthesizer: SpeechSynthesizer = self.gateway.tts
        self.synthesizer.clock = lambda: self.elapsed_seconds
        self.socket: AsyncMock = AsyncMock(spec=WebSocket, headers={})
        self.socket.send_text.side_effect = self.receive_text
        self.gateway.clients.add(self.socket)

    def respond(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.response

    def receive_text(self, text: str) -> None:
        self.events.append(json.loads(text))

    async def finish_stream(self) -> None:
        task = self.synthesizer.active_task
        assert task is not None
        await asyncio.wait_for(task, timeout=5)

    async def test_stereo_request_reassembles_frames_without_logging_audio(
        self,
    ) -> None:
        pcm = bytes(range(256)) * 25
        stream = PcmStream(pcm[:1], pcm[1:7], pcm[7:])
        self.response = httpx.Response(
            200, headers={"X-Sample-Rate": "16000", "X-Channels": "2"}, stream=stream
        )
        bar = Mock(spec=BarProcess)
        self.gateway.bar = bar
        question: dict[str, object] = {
            "type": "assistant_message",
            "kind": "question",
            "text": "  Which day? ",
        }
        await self.gateway.broadcast(question)
        await self.finish_stream()
        (request,) = self.requests
        assert request.method == "POST"
        assert request.url == f"{SPEECH_URL}/audio/speech"
        assert request.headers["Authorization"] == "Bearer speech-only"
        assert json.loads(request.content) == {
            "model": "clone",
            "voice": "speaker",
            "input": "Which day?",
            "stream": True,
            "response_format": "pcm",
            "references": [{"audio_path": "voice.wav", "text": "Hello"}],
        }
        assert self.events[0] == question
        assert self.events[-1] == {
            "type": "tts_done",
            "speech_id": 1,
            "duration_s": 0.1,
        }
        received = bytearray()
        for event in self.events[1:-1]:
            assert event["type"] == "tts_audio" and event["speech_id"] == 1
            assert (event["sample_rate"], event["channels"]) == (16000, 2)
            encoded_pcm = event["pcm"]
            assert isinstance(encoded_pcm, str)
            chunk = base64.b64decode(encoded_pcm, validate=True)
            assert 0 < len(chunk) <= 4096 and len(chunk) % 4 == 0
            received.extend(chunk)
        assert received == pcm
        await self.gateway.stop("button")
        assert [call.args[0]["type"] for call in bar.send.call_args_list] == [
            "assistant_message",
            "stopped",
        ]
        logged = [
            json.loads(line.split(" ", 1)[1])["type"]
            for line in self.session_log.read_text().splitlines()
        ]
        assert logged == ["assistant_message", "tts_done", "tts_stop", "stopped"]

    async def test_mic_interrupts_queued_audio_after_stream_completion_once(
        self,
    ) -> None:
        await self.gateway.on_executor_event({"type": "done", "answer": "Hello world."})
        await self.finish_stream()
        assert self.events[1]["sample_rate"] == 24000
        assert self.events[1]["channels"] == 1
        self.elapsed_seconds = 0.5
        loud = array("h", [2000] * 2048).tobytes()
        await self.gateway.on_mic(loud)
        await self.gateway.on_mic(loud)
        assert self.events[-3:] == [
            {"type": "tts_done", "speech_id": 1, "duration_s": 1.0},
            {"type": "tts_stop", "speech_id": 1, "reason": "speech_started"},
            {"type": "speech_started"},
        ]
        assert self.gateway.memory.recent_lines() == [
            "  you: done Hello world.",
            '  conversation: Assistant speech interrupted after 0.5s (heard: "Hello...")',
        ]

    async def test_switching_conversations_keeps_interrupted_speech_with_its_reply(
        self,
    ) -> None:
        """Stopping on a new card put words from the previous reply in its memory."""
        await self.gateway.open_conversation("first")
        await self.gateway.on_executor_event({"type": "done", "answer": "Hello world."})
        await self.finish_stream()
        self.elapsed_seconds = 0.5
        self.events.clear()
        await self.gateway.open_conversation("first")
        assert not self.events

        await self.gateway.open_conversation("second")
        await self.gateway.stop("button")
        assert self.gateway.memory.lines() == []
        assert [event for event in self.events if event["type"] == "tts_stop"] == [
            {"type": "tts_stop", "speech_id": 1, "reason": "other conversation"}
        ]
        await self.gateway.open_conversation("first")
        assert self.gateway.memory.lines() == [
            "  you: done Hello world.",
            '  conversation: Assistant speech interrupted after 0.5s (heard: "Hello...")',
        ]

    async def test_switching_conversations_stops_late_audio_without_an_interruption(
        self,
    ) -> None:
        """A browser can still have the previous card's audio queued after its estimated end."""
        for has_running_task in (False, True):
            with self.subTest(has_running_task=has_running_task):
                self.gateway.conversation = None
                self.gateway.other_memories.clear()
                self.gateway.memory.reset()
                self.elapsed_seconds = 0.0
                speech_id = await self.synthesizer.speak("Hello world.", "done")
                assert speech_id is not None
                await self.finish_stream()
                self.elapsed_seconds = 1.1
                self.events.clear()
                if has_running_task:
                    running_task = asyncio.create_task(asyncio.sleep(60))
                    self.gateway.task = running_task
                else:
                    pass
                await self.gateway.open_conversation("next")
                assert [
                    event for event in self.events if event["type"] == "tts_stop"
                ] == [
                    {
                        "type": "tts_stop",
                        "speech_id": speech_id,
                        "reason": "other conversation",
                    }
                ]
                await self.gateway.open_conversation(None)
                assert self.gateway.memory.lines() == (
                    ["  (interrupted: other conversation)"] if has_running_task else []
                )

    async def test_stop_and_superseding_reply_stop_delayed_audio_without_interruption(
        self,
    ) -> None:
        """Explicit stops and newer replies must flush delayed browser audio without recording an interruption."""
        for reason in ("bar", "superseded", "shutdown", "disconnect"):
            with self.subTest(reason=reason):
                self.elapsed_seconds = 0.0
                speech_id = await self.synthesizer.speak("First reply.", "progress")
                assert speech_id is not None
                await self.finish_stream()
                self.elapsed_seconds = 1.1
                self.events.clear()
                await self.gateway.stop(reason)
                expected = (
                    [
                        {"type": "tts_stop", "speech_id": speech_id, "reason": reason},
                        "stopped",
                    ]
                    if reason not in ("shutdown", "disconnect")
                    else ["stopped"]
                )
                actual = [
                    "stopped" if event["type"] == "stopped" else event
                    for event in self.events
                ]
                assert actual == expected
                assert self.gateway.memory.lines() == []

        self.elapsed_seconds = 0.0
        first_speech_id = await self.synthesizer.speak("Checking.", "progress")
        assert first_speech_id is not None
        await self.finish_stream()
        self.elapsed_seconds = 1.1
        self.events.clear()
        next_speech_id = await self.synthesizer.speak("All done.", "done")
        assert next_speech_id == first_speech_id + 1
        await self.finish_stream()
        assert self.events[0] == {
            "type": "tts_stop",
            "speech_id": first_speech_id,
            "reason": "superseded",
        }
        assert self.events[1]["type"] == "tts_audio"
        assert self.events[1]["speech_id"] == next_speech_id
        assert self.gateway.memory.lines() == []

    async def test_stop_during_conversation_switch_ends_the_waiting_request(
        self,
    ) -> None:
        """A request waiting for the previous audio to stop could run after another client pressed Stop."""
        await self.check_cancelled_switch(disconnect=False)

    async def test_losing_the_requesting_browser_during_a_switch(self) -> None:
        """A failed write to the requesting browser let its command run for the remaining browser."""
        await self.check_cancelled_switch(disconnect=True)

    async def check_cancelled_switch(self, *, disconnect: bool) -> None:
        await self.gateway.open_conversation("first")
        await self.synthesizer.speak("Hello world.", "done")
        await self.finish_stream()
        other = AsyncMock(spec=WebSocket, headers={})
        request = {"type": "text", "conversation": "next", "id": "b", "text": "open"}
        other.receive.side_effect = [
            {"type": "websocket.receive", "text": json.dumps(request)},
            {"type": "websocket.disconnect"},
        ]
        stop: asyncio.Task[None] | None = None

        async def receive(text: str) -> None:
            nonlocal stop
            self.receive_text(text)
            if self.events[-1]["type"] != "tts_stop":
                return
            elif disconnect:
                raise OSError("browser closed")
            else:
                stop = asyncio.create_task(self.gateway.stop("button"))
                await asyncio.sleep(0)

        if disconnect:
            other.send_text.side_effect = receive
        else:
            self.socket.send_text.side_effect = receive
        with (
            patch.object(server, "gateway", self.gateway),
            patch("gateway.browser_sender.EVENT_HIGH_WATER", 1),
        ):
            await asyncio.wait_for(server.client_socket(other), timeout=5)
        if not disconnect:
            assert stop is not None
            await asyncio.wait_for(stop, timeout=5)
        else:
            pass
        assert self.gateway.conversation == "first"
        assert [event for event in self.events if event.get("request") == "b"] == [
            {"type": "ended", "request": "b"}
        ]

    async def test_mic_interrupts_audio_after_a_gap_in_the_stream(self) -> None:
        """A gap counted as playback left the last audio playing over the listener."""

        async def delayed_stream() -> AsyncIterator[bytes]:
            yield bytes(24000)
            self.elapsed_seconds = 1.2
            yield bytes(24000)

        self.response = httpx.Response(200, content=delayed_stream())
        await self.synthesizer.speak("Hello world.", "done")
        await self.finish_stream()
        self.elapsed_seconds = 1.3
        await self.gateway.on_mic(array("h", [2000] * 2048).tobytes())
        assert self.events[-3:] == [
            {"type": "tts_done", "speech_id": 1, "duration_s": 1.0},
            {"type": "tts_stop", "speech_id": 1, "reason": "speech_started"},
            {"type": "speech_started"},
        ]
        assert self.gateway.memory.lines() == [
            '  conversation: Assistant speech interrupted after 0.6s (heard: "Hello...")'
        ]

    async def test_barge_in_stops_audio_delivered_late_to_the_browser(self) -> None:
        """A delayed browser kept playing after the gateway thought the reply had ended."""
        release = asyncio.Event()

        async def delayed_send(text: str) -> None:
            await release.wait()
            self.receive_text(text)

        self.socket.send_text.side_effect = delayed_send
        sender = BrowserSender(self.socket)
        self.gateway.browser_senders[self.socket] = sender
        self.addAsyncCleanup(sender.stop)
        self.response = httpx.Response(200, content=bytes(24000))
        await self.synthesizer.speak("Hello world.", "done")
        await self.finish_stream()
        assert not self.events

        self.elapsed_seconds = 0.2
        release.set()
        assert sender.writer is not None
        await asyncio.wait_for(sender.writer, timeout=5)
        assert self.events[-1] == {
            "type": "tts_done",
            "speech_id": 1,
            "duration_s": 0.5,
        }
        self.events.clear()

        self.elapsed_seconds = 0.55
        await self.gateway.on_mic(array("h", [2000] * 2048).tobytes())
        await asyncio.wait_for(sender.writer, timeout=5)
        assert self.events == [
            {"type": "tts_stop", "speech_id": 1, "reason": "speech_started"},
            {"type": "speech_started"},
        ]
        assert self.gateway.memory.lines() == []

    async def test_short_sound_does_not_interrupt_tts_before_the_minimum(self) -> None:
        """A notification sound must not cut off a reply before it lasts long enough."""
        await self.gateway.on_executor_event({"type": "done", "answer": "Hello world."})
        await self.finish_stream()
        self.elapsed_seconds = 0.5
        loud = array("h", [2000] * 2048).tobytes()
        with patch.object(speech_module, "TTS_BARGE_IN_MIN_SECONDS", 1.0):
            for _ in range(5):
                await self.gateway.on_mic(loud)
            assert all(event["type"] != "tts_stop" for event in self.events)
            for _ in range(3):
                await self.gateway.on_mic(loud)
        assert self.events[-1] == {
            "type": "tts_stop",
            "speech_id": 1,
            "reason": "speech_started",
        }

    async def start_reply_with_running_task(self) -> None:
        """Leaves a reply audible and a task that may act."""
        self.gateway.executor = Mock(may_act=ActionPermission())
        self.gateway.executor.may_act.set()
        await self.synthesizer.speak("Hello world.", "progress")
        await self.finish_stream()
        self.events.clear()

    async def turn_on_capsule_microphone(self) -> None:
        with (
            patch.object(bar_control_module, "MACOS", True),
            patch.object(
                bar_control_module,
                "settings",
                bar_control_module.settings.model_copy(update={"native_client": True}),
            ),
        ):
            await self.gateway.receive_mic_state({"active": True})

    async def test_echo_of_the_first_reply_is_not_heard_as_speech(self) -> None:
        """One loud chunk of echo cut off the reply, began an utterance and paused the task."""
        loud = array("h", [2000] * 2048).tobytes()
        quiet = bytes(4096)
        await self.turn_on_capsule_microphone()
        await self.start_reply_with_running_task()
        with patch.object(self.gateway, "transcribe", AsyncMock(return_value="Hello")):
            for chunk in (loud, quiet, quiet, loud, quiet, quiet):
                await self.gateway.on_mic(chunk)
                await asyncio.sleep(0)
            assert self.gateway.transcribe.await_count == 2
        assert self.events == [] and not self.gateway.speech
        assert not self.gateway.held_audio and self.gateway.held_transcription is None
        assert self.gateway.pending is None
        assert self.gateway.executor.may_act.is_set()

    async def test_a_one_chunk_stop_during_the_first_reply_stops_the_task(self) -> None:
        """A spoken 停 can be one chunk, and must work before the echo cancellation has adapted."""
        loud = array("h", [2000] * 2048).tobytes()
        quiet = bytes(4096)
        recognized = asyncio.Event()

        async def transcribe(pcm: bytes) -> str:
            assert pcm == quiet + loud + quiet + quiet
            await recognized.wait()
            return "停"

        await self.turn_on_capsule_microphone()
        await self.start_reply_with_running_task()
        running = self.gateway.task = asyncio.create_task(asyncio.Event().wait())
        self.gateway.executor.stop_loading = AsyncMock()
        with patch.object(self.gateway, "transcribe", transcribe):
            for chunk in (quiet, loud, quiet, quiet):
                await self.gateway.on_mic(chunk)
            await asyncio.sleep(0)
            assert self.events == [] and self.gateway.executor.may_act.is_set()
            transcription = self.gateway.held_transcription
            assert transcription is not None
            recognized.set()
            await asyncio.wait_for(transcription, timeout=5)
        assert running.cancelled()
        self.gateway.executor.stopped.set.assert_called_once_with()
        assert [event["type"] for event in self.events] == [
            "user_text",
            "tts_stop",
            "stopped",
        ]
        assert self.events[-1]["reason"] == "voice"

    async def test_words_after_a_held_chunk_join_it(self) -> None:
        """A stop recognised on its own would drop the request that the user went on to say."""
        loud = array("h", [2000] * 2048).tobytes()
        quiet = bytes(4096)
        await self.turn_on_capsule_microphone()
        await self.start_reply_with_running_task()
        with patch.object(self.gateway, "transcribe", side_effect=asyncio.Event().wait):
            for chunk in (loud, quiet, quiet):
                await self.gateway.on_mic(chunk)
            transcription = self.gateway.held_transcription
            assert transcription is not None
            for chunk in (loud, loud):
                await self.gateway.on_mic(chunk)
            await asyncio.gather(transcription, return_exceptions=True)
        assert transcription.cancelled()
        assert self.gateway.speech == [loud, quiet, quiet, loud, loud]

    async def test_stop_button_drops_a_held_chunk(self) -> None:
        """A stop word recognised after the button was pressed could end the next task."""
        await self.turn_on_capsule_microphone()
        await self.start_reply_with_running_task()
        self.gateway.executor.stop_loading = AsyncMock()
        with patch.object(self.gateway, "transcribe", side_effect=asyncio.Event().wait):
            for chunk in (
                array("h", [2000] * 2048).tobytes(),
                bytes(4096),
                bytes(4096),
            ):
                await self.gateway.on_mic(chunk)
            transcription = self.gateway.held_transcription
            assert transcription is not None
            await self.gateway.stop("button")
            await asyncio.gather(transcription, return_exceptions=True)
        assert transcription.cancelled() and not self.gateway.held_audio

    async def test_failed_recognition_of_a_held_chunk_leaves_later_ones_heard(
        self,
    ) -> None:
        """One failed request must not leave every later single-chunk stop unheard."""
        loud = array("h", [2000] * 2048).tobytes()
        await self.turn_on_capsule_microphone()
        await self.start_reply_with_running_task()
        self.gateway.executor.stop_loading = AsyncMock()
        replies = AsyncMock(side_effect=[httpx.ConnectError("down"), "stop"])
        with patch.object(self.gateway, "transcribe", replies):
            for _ in range(2):
                for chunk in (loud, bytes(4096), bytes(4096)):
                    await self.gateway.on_mic(chunk)
                transcription = self.gateway.held_transcription
                assert transcription is not None
                await asyncio.wait_for(transcription, timeout=5)
        assert self.events[-1]["type"] == "stopped"

    async def test_two_loud_chunks_interrupt_the_first_reply(self) -> None:
        """Speech over the first reply must stop it and keep the sound of its first chunk."""
        first, second = (array("h", [level] * 2048).tobytes() for level in (2000, 3000))
        await self.turn_on_capsule_microphone()
        await self.start_reply_with_running_task()
        await self.gateway.on_mic(first)
        await self.gateway.on_mic(second)
        assert [event["type"] for event in self.events] == [
            "tts_stop",
            "speech_started",
        ]
        assert self.gateway.speech == [first, second]
        assert not self.gateway.executor.may_act.is_set()

    async def test_one_loud_chunk_interrupts_outside_the_first_reply(self) -> None:
        """Waiting for a second chunk at any other time makes every interruption slower."""
        loud = array("h", [2000] * 2048).tobytes()
        for case in ("later reply", "after the first reply", "browser"):
            with self.subTest(case):
                self.gateway.speech = []
                if case == "browser":
                    await self.gateway.receive_mic_state({"active": False})
                    await self.gateway.receive_mic_state({"active": True})
                else:
                    await self.gateway.receive_mic_state({"active": False})
                    await self.turn_on_capsule_microphone()
                await self.start_reply_with_running_task()
                if case == "later reply":
                    await self.gateway.on_mic(bytes(4096))
                    await self.start_reply_with_running_task()
                elif case == "after the first reply":
                    await self.gateway.on_mic(bytes(4096))
                    self.elapsed_seconds += 60
                else:
                    pass
                await self.gateway.on_mic(loud)
                assert self.events[-1] == {"type": "speech_started"}
                assert not self.gateway.executor.may_act.is_set()

    async def test_barge_in_stops_a_reply_started_after_the_minimum(self) -> None:
        """A reply could talk over the user if no TTS was playing at the threshold."""
        loud = array("h", [2000] * 2048).tobytes()
        with patch.object(speech_module, "TTS_BARGE_IN_MIN_SECONDS", 0.2):
            for _ in range(3):
                await self.gateway.on_mic(loud)
            await self.synthesizer.speak("Hello world.", "done")
            await self.finish_stream()
            for _ in range(3):
                await self.gateway.on_mic(loud)
        assert [event for event in self.events if event["type"] == "tts_stop"] == [
            {"type": "tts_stop", "speech_id": 1, "reason": "speech_started"}
        ]

    async def test_quiet_chunk_resets_the_barge_in_minimum(self) -> None:
        """A pause inside an utterance must break the continuous-speech minimum."""
        await self.gateway.on_executor_event({"type": "done", "answer": "Hello world."})
        await self.finish_stream()
        self.elapsed_seconds = 0.5
        loud = array("h", [2000] * 2048).tobytes()
        quiet = array("h", [0] * 2048).tobytes()
        with patch.object(speech_module, "TTS_BARGE_IN_MIN_SECONDS", 1.0):
            for _ in range(5):
                await self.gateway.on_mic(loud)
            await self.gateway.on_mic(quiet)
            for _ in range(3):
                await self.gateway.on_mic(loud)
        assert all(event["type"] != "tts_stop" for event in self.events)

    async def test_disabled_barge_in_keeps_tts_playing(self) -> None:
        await self.gateway.on_executor_event({"type": "done", "answer": "Hello world."})
        await self.finish_stream()
        self.elapsed_seconds = 0.5
        loud = array("h", [2000] * 2048).tobytes()
        with patch.object(speech_module, "TTS_BARGE_IN", False):
            for _ in range(10):
                await self.gateway.on_mic(loud)
        assert all(event["type"] != "tts_stop" for event in self.events)

    async def test_in_flight_interruption_is_limited_to_delivered_pcm(self) -> None:
        stream = PcmStream(bytes(24000), pause=True)
        self.response = httpx.Response(200, stream=stream)
        assert await self.synthesizer.speak("请打开报告", "progress") == 1
        await asyncio.wait_for(stream.paused.wait(), timeout=5)
        self.elapsed_seconds = 3.0
        interrupted = await self.synthesizer.cancel("voice")
        assert stream.closed
        assert interrupted == InterruptedSpeech(
            speech_id=1,
            text="请打开报告",
            played_seconds=0.5,
            heard_prefix="请打",
            reason="voice",
        )
        assert await self.synthesizer.cancel("button") is None
        assert [event["type"] for event in self.events].count("tts_stop") == 1
        assert all(event["type"] != "tts_done" for event in self.events)
        assert len(self.gateway.memory.events) == 1
        assert self.gateway.memory.events[0].kind is EventKind.DIALOGUE

    async def test_stop_before_first_complete_frame_records_no_heard_words(
        self,
    ) -> None:
        stream = PcmStream(b"\x01", pause=True)
        self.response = httpx.Response(200, stream=stream)
        await self.gateway.broadcast(
            {"type": "confirm_request", "action": {"action": "click", "target": "Send"}}
        )
        await asyncio.wait_for(stream.paused.wait(), timeout=5)
        self.elapsed_seconds = 3.0
        await self.gateway.stop("button")
        assert stream.closed
        assert [event["type"] for event in self.events] == [
            "confirm_request",
            "tts_stop",
            "stopped",
        ]
        assert self.gateway.memory.lines() == [
            "  conversation: Assistant speech interrupted before playback (button)"
        ]

    async def delay_progress(self) -> tuple[asyncio.Event, asyncio.Task[None]]:
        sending, resume = asyncio.Event(), asyncio.Event()

        async def send(text: str) -> None:
            self.receive_text(text)
            if self.events[-1].get("text") == "Checking":
                sending.set()
                await resume.wait()
            else:
                pass

        self.socket.send_text.side_effect = send
        pending = asyncio.create_task(
            self.gateway.broadcast(
                {"type": "assistant_message", "kind": "progress", "text": "Checking"}
            )
        )
        await asyncio.wait_for(sending.wait(), timeout=5)
        return resume, pending

    async def test_typed_answer_stops_only_the_matching_question(self) -> None:
        """A question could start or keep playing after the browser accepted its answer."""
        gateway = self.gateway
        gateway.task = asyncio.current_task()
        owner = gateway.executor = gateway.make_executor(
            False, gateway.on_executor_event
        )
        owner.may_act.set()
        for chunks in ((), (bytes(2400),)):
            stream = PcmStream(*chunks, pause=True)
            self.response = httpx.Response(200, stream=stream)
            question = asyncio.create_task(gateway.ask_user("Which month?", owner))
            await asyncio.wait_for(stream.paused.wait(), timeout=5)
            question_id = gateway.question_id
            await gateway.answer_question(question_id - 1, "April")
            await gateway.answer_question(question_id, "  ")
            assert not stream.closed and not question.done()
            await gateway.answer_question(question_id, "May")
            assert await question == "May"
            assert stream.closed
            assert self.events[-1] == {
                "type": "tts_stop",
                "speech_id": self.synthesizer.next_speech_id,
                "reason": "superseded",
            }

        self.response = httpx.Response(200, content=bytes(2400))
        await gateway.on_executor_event({"type": "done", "answer": "May report."})
        await self.finish_stream()
        await gateway.answer_question(question_id, "June")
        assert self.events[-1]["type"] == "tts_done"
        assert not any("speech interrupted" in line for line in gateway.memory.lines())

    async def test_typed_answer_leaves_a_replacement_playing(self) -> None:
        """A newer reply can already own the speaker when the answer arrives."""
        gateway = self.gateway
        gateway.task = asyncio.current_task()
        owner = gateway.executor = gateway.make_executor(
            False, gateway.on_executor_event
        )
        owner.may_act.set()
        question = asyncio.create_task(gateway.ask_user("Which month?", owner))
        await asyncio.sleep(0)
        await self.finish_stream()
        replacement = PcmStream(bytes(2400), pause=True)
        self.response = httpx.Response(200, stream=replacement)
        await gateway.broadcast(
            {"type": "assistant_message", "kind": "progress", "text": "Checking."}
        )
        await asyncio.wait_for(replacement.paused.wait(), timeout=5)
        await gateway.answer_question(gateway.question_id, "May")
        assert await question == "May"
        assert not replacement.closed
        await self.synthesizer.cancel(
            "shutdown", emit_stop=False, record_interruption=False
        )

    async def test_quiet_progress_keeps_captions_and_requested_speech(self) -> None:
        """An automatic update must not cut off the status the user just asked for."""
        quiet = from_command_line(["--no-tts-progress"])
        self.enterContext(patch.object(tts_module, "settings", quiet))
        update = {"type": "assistant_message", "kind": "progress", "text": "Checking"}
        await self.gateway.on_executor_event(update)
        assert self.events == [update] and self.synthesizer.active_task is None

        self.gateway.pending = asyncio.current_task()
        await self.gateway.broadcast({**update, "requested": True, "snapshot": True})
        await self.finish_stream()
        await self.gateway.on_executor_event({**update, "text": "Comparing"})
        assert self.events[-1]["text"] == "Comparing"
        assert not any(event["type"] == "tts_stop" for event in self.events)

        self.gateway.waiting.append(WaitingRequest("Open the report", from_text=False))
        await self.gateway.ask_about_waiting()
        await self.finish_stream()
        spoken = [json.loads(request.content)["input"] for request in self.requests]
        assert len(spoken) == 2 and spoken[0] == "Checking"
        assert "Open the report" in spoken[1]

    async def test_slow_progress_cannot_interrupt_a_newer_confirmation(self) -> None:
        resume, pending = await self.delay_progress()
        confirm = {
            "type": "confirm_request",
            "id": 1,
            "action": {"action": "click", "target": "Send"},
        }
        await self.gateway.broadcast(confirm)
        await self.finish_stream()
        resume.set()
        await asyncio.wait_for(pending, timeout=5)
        assert self.synthesizer.next_speech_id == 1
        assert "Send" in json.loads(self.requests[0].content)["input"]
        assert not any(event["type"] == "tts_stop" for event in self.events)

    async def test_stop_during_delivery_drops_the_unspoken_progress(self) -> None:
        resume, pending = await self.delay_progress()
        await self.gateway.stop("button")
        resume.set()
        await asyncio.wait_for(pending, timeout=5)
        assert self.synthesizer.next_speech_id == 0

    async def test_silent_events_leave_delayed_progress_alone(self) -> None:
        resume, pending = await self.delay_progress()
        await self.gateway.broadcast({"type": "phase", "phase": "observing"})
        resume.set()
        await asyncio.wait_for(pending, timeout=5)
        await self.finish_stream()
        assert json.loads(self.requests[0].content)["input"] == "Checking"

    async def test_old_requested_progress_cannot_displace_a_pending_reply(self) -> None:
        resume, pending = await self.delay_progress()
        await self.gateway.broadcast(
            {
                "type": "assistant_message",
                "kind": "progress",
                "text": "Old",
                "requested": True,
            }
        )
        resume.set()
        await asyncio.wait_for(pending, timeout=5)
        await self.finish_stream()
        assert json.loads(self.requests[0].content)["input"] == "Checking"

    async def test_only_the_latest_reply_starts_while_stopping_a_previous_one(
        self,
    ) -> None:
        await self.synthesizer.speak("Starting", "progress")
        await self.finish_stream()
        stopping, resume = asyncio.Event(), asyncio.Event()

        async def hold_first_stop(text: str) -> None:
            self.receive_text(text)
            if self.events[-1]["type"] == "tts_stop":
                stopping.set()
                await resume.wait()
            else:
                pass

        self.socket.send_text.side_effect = hold_first_stop
        older = asyncio.create_task(self.synthesizer.speak("Checking", "progress"))
        await asyncio.wait_for(stopping.wait(), timeout=5)
        latest = asyncio.create_task(self.synthesizer.speak("Confirm Send?", "confirm"))
        await asyncio.sleep(0)
        resume.set()
        assert await asyncio.wait_for(older, timeout=5) is None
        assert await asyncio.wait_for(latest, timeout=5) == 2

    async def test_final_reply_supersedes_progress_without_a_false_interruption(
        self,
    ) -> None:
        stream = PcmStream(b"\x00\x01", pause=True)
        self.response = httpx.Response(200, stream=stream)
        await self.gateway.broadcast(
            {"type": "assistant_message", "kind": "progress", "text": "Checking"}
        )
        await asyncio.wait_for(stream.paused.wait(), timeout=5)
        assert await self.synthesizer.speak("  ", "done") is None
        assert not stream.closed
        self.response = httpx.Response(200, content=bytes(2400))
        await self.gateway.broadcast({"type": "done", "answer": "All done."})
        await self.finish_stream()
        assert stream.closed
        assert self.events[1]["type"] == "tts_audio"
        assert self.events[3] == {
            "type": "tts_stop",
            "speech_id": 1,
            "reason": "superseded",
        }
        assert self.events[4]["speech_id"] == 2
        assert self.events[-1] == {
            "type": "tts_done",
            "speech_id": 2,
            "duration_s": 0.05,
        }
        self.elapsed_seconds = 0.05
        assert await self.synthesizer.cancel("speech_started") is None
        assert self.events[-1]["type"] == "tts_done"
        assert self.gateway.memory.lines() == []

    async def test_non_user_stops_never_record_an_interruption(self) -> None:
        for reason in ("superseded", "shutdown", "disconnect"):
            with self.subTest(reason=reason):
                self.events.clear()
                await self.synthesizer.speak("Hello", "done")
                await self.gateway.stop(reason)
                types = [event["type"] for event in self.events]
                assert types == (
                    ["tts_stop", "stopped"] if reason == "superseded" else ["stopped"]
                )
                assert self.gateway.memory.lines() == []

    async def test_barge_in_during_supersession_also_stops_the_new_reply(self) -> None:
        """A final answer could start after the listener interrupted a progress update."""
        await self.check_barge_in_during_supersession()

    async def test_barge_in_threshold_reached_during_supersession(self) -> None:
        """The first microphone chunk met the minimum while the old reply was closing."""
        with patch.object(speech_module, "TTS_BARGE_IN_MIN_SECONDS", 0.1):
            await self.check_barge_in_during_supersession()

    async def check_barge_in_during_supersession(self) -> None:
        stream = PcmStream(b"\x00\x01", pause=True)
        self.response = httpx.Response(200, stream=stream)
        await self.synthesizer.speak("Checking", "progress")
        await asyncio.wait_for(stream.paused.wait(), timeout=5)
        self.response = httpx.Response(200, content=bytes(2400))
        await asyncio.gather(
            self.gateway.broadcast({"type": "done", "answer": "All done."}),
            self.gateway.on_mic(array("h", [2000] * 2048).tobytes()),
        )
        assert stream.closed
        assert self.events[-1] == {"type": "speech_started"}
        assert [event["type"] for event in self.events].count("tts_audio") == 1
        assert self.synthesizer.active_state is None

    async def test_answer_arriving_while_user_is_speaking_is_not_spoken(
        self,
    ) -> None:
        """A task finishing mid-utterance must not talk over the listener."""
        loud = array("h", [2000] * 2048).tobytes()
        await self.gateway.on_mic(loud)
        assert self.gateway.speech
        await self.gateway.broadcast({"type": "done", "answer": "All done."})
        assert self.events[-1] == {"type": "done", "answer": "All done."}
        assert self.requests == []
        assert self.synthesizer.active_task is None
        self.gateway.speech.clear()
        await self.gateway.broadcast({"type": "done", "answer": "Next answer."})
        await self.finish_stream()
        assert len(self.requests) == 1
        assert self.events[-1]["type"] == "tts_done"

    async def test_broadcast_waits_for_blocked_browser_before_starting_speech(
        self,
    ) -> None:
        """Speech waits until blocked browser queues clear and skips if speech starts meanwhile."""
        release = asyncio.Event()
        delivered: list[str] = []

        async def slow_send(text: str) -> None:
            await release.wait()
            delivered.append(text)

        self.socket.send_text.side_effect = slow_send
        sender = BrowserSender(self.socket)
        self.gateway.browser_senders[self.socket] = sender
        try:
            for index in range(EVENT_HIGH_WATER):
                sender.enqueue("action", f'{{"type":"action","id":{index}}}')
            blocked_broadcast = asyncio.create_task(
                self.gateway.broadcast({"type": "done", "answer": "After delivery."})
            )
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert not blocked_broadcast.done()
            assert self.requests == []
            release.set()
            await asyncio.wait_for(blocked_broadcast, timeout=5)
            await self.finish_stream()
            assert len(self.requests) == 1

            release.clear()
            for index in range(EVENT_HIGH_WATER):
                sender.enqueue("action", f'{{"type":"action","id":{index}}}')
            interrupted_broadcast = asyncio.create_task(
                self.gateway.broadcast({"type": "done", "answer": "Too late."})
            )
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert not interrupted_broadcast.done()
            mic_task = asyncio.create_task(
                self.gateway.on_mic(array("h", [2000] * 2048).tobytes())
            )
            await asyncio.sleep(0)
            release.set()
            await asyncio.wait_for(
                asyncio.gather(interrupted_broadcast, mic_task), timeout=5
            )
            assert len(self.requests) == 1
            assert self.synthesizer.active_task is None
        finally:
            release.set()
            await sender.stop()
            self.gateway.browser_senders.pop(self.socket, None)

    async def test_a_slow_browser_cannot_replay_an_answered_confirmation(self) -> None:
        """The user already declined on another browser while this one was blocked."""
        release = asyncio.Event()
        sender = BrowserSender(self.socket)
        self.gateway.browser_senders[self.socket] = sender

        async def slow_send(text: str) -> None:
            await release.wait()
            self.receive_text(text)

        self.socket.send_text.side_effect = slow_send
        other = AsyncMock()
        self.gateway.clients.add(other)
        try:
            for index in range(EVENT_HIGH_WATER):
                sender.enqueue("action", json.dumps({"type": "action", "id": index}))
            confirmation = asyncio.create_task(
                self.gateway.ask_confirm({"action": "click", "label": "Submit"})
            )
            await asyncio.sleep(0)
            prompt = json.loads(other.send_text.await_args.args[0])
            assert prompt["type"] == "confirm_request"
            assert self.gateway.pending_confirm is not None
            self.gateway.pending_confirm.set_result(False)
            release.set()
            assert not await asyncio.wait_for(confirmation, timeout=5)
            assert self.requests == []
            assert self.synthesizer.active_task is None
        finally:
            release.set()
            await sender.stop()

    async def test_confirmation_answered_while_stopping_previous_speech(self) -> None:
        """The gateway spoke a declined prompt after it finished stopping the previous reply."""
        await self.synthesizer.speak("Checking", "progress")
        await self.finish_stream()

        def decline_during_stop(text: str) -> None:
            self.receive_text(text)
            if self.events[-1]["type"] == "tts_stop":
                assert self.gateway.pending_confirm is not None
                self.gateway.pending_confirm.set_result(False)
            else:
                pass

        self.socket.send_text.side_effect = decline_during_stop
        confirmation = self.gateway.ask_confirm({"action": "click", "target": "Send"})
        assert not await asyncio.wait_for(confirmation, timeout=5)
        await asyncio.sleep(0)
        assert len(self.requests) == 1
        assert self.synthesizer.active_task is None

    async def test_last_browser_disconnect_closes_the_stream(self) -> None:
        stream = PcmStream(b"\x00\x01", pause=True)
        self.response = httpx.Response(200, stream=stream)
        await self.synthesizer.speak("Hello", "done")
        await asyncio.wait_for(stream.paused.wait(), timeout=5)
        other = AsyncMock(spec=WebSocket, headers={})
        other.receive.return_value = self.socket.receive.return_value = {
            "type": "websocket.disconnect"
        }
        with patch.object(server, "gateway", self.gateway):
            await server.client_socket(other)
            assert not stream.closed
            await server.client_socket(self.socket)
        assert stream.closed
        assert self.gateway.memory.lines() == []
        assert not self.session_log.exists()
        await self.gateway.broadcast({"type": "done", "answer": "No listener"})
        assert self.synthesizer.active_task is None

    async def test_last_browser_disconnect_releases_tts_cancel_blocked_on_stalled_sender(
        self,
    ) -> None:
        """Disconnecting the last stalled browser must wake tts.cancel before disconnect cleanup awaits speech_lock."""
        release = asyncio.Event()
        release.set()
        listening = asyncio.Event()
        disconnect = asyncio.Event()

        async def slow_send(text: str) -> None:
            if json.loads(text).get("type") == "tts_audio":
                release.clear()
            else:
                pass
            await release.wait()

        async def receive() -> dict[str, str]:
            listening.set()
            await disconnect.wait()
            return {"type": "websocket.disconnect"}

        self.response = httpx.Response(200, content=bytes(2400))
        self.socket.send_text.side_effect = slow_send
        self.socket.receive.side_effect = receive
        self.gateway.clients.clear()
        try:
            with (
                patch.object(server, "gateway", self.gateway),
                patch("gateway.browser_sender.EVENT_HIGH_WATER", 2),
            ):
                client_task = asyncio.create_task(server.client_socket(self.socket))
                await asyncio.wait_for(listening.wait(), timeout=2)
                sender = self.gateway.browser_senders[self.socket]
                await self.synthesizer.speak("First reply", "done")
                await self.finish_stream()
                barge_in = asyncio.create_task(
                    self.synthesizer.cancel("speech_started")
                )
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                assert self.synthesizer.speech_lock.locked()
                assert not sender.writable.is_set()
                assert not barge_in.done()
                disconnect.set()
                await asyncio.wait_for(asyncio.gather(client_task, barge_in), timeout=2)
                assert sender.closed
                assert sender.writer is None or sender.writer.done()
        finally:
            disconnect.set()
            release.set()

    async def test_http_and_pcm_failures_leave_text_and_allow_another_reply(
        self,
    ) -> None:
        for response in (
            httpx.Response(503),
            httpx.Response(200, headers={"X-Bit-Depth": "8"}, content=b"invalid"),
        ):
            self.response = response
            with self.assertLogs("gateway.session.tts", level="WARNING") as warnings:
                await self.gateway.broadcast(
                    {"type": "done", "answer": "Still visible"}
                )
                await self.finish_stream()
            assert "TTS request failed for speech_id=" in warnings.output[0]
            assert await self.synthesizer.cancel("button") is None
        assert [event["type"] for event in self.events] == ["done", "done"]
        self.response = httpx.Response(200, content=bytes(2400))
        await self.gateway.broadcast({"type": "done", "answer": "Recovered"})
        await self.finish_stream()
        assert self.events[-1]["type"] == "tts_done"

    async def test_stream_failure_keeps_queued_audio_interruptible(
        self,
    ) -> None:
        """A broken stream left the browser playing the old reply after a new one started."""

        async def interrupted_stream() -> AsyncIterator[bytes]:
            yield bytes(2400)
            raise httpx.ReadError("speech stream disconnected")

        self.response = httpx.Response(200, content=interrupted_stream())
        await self.synthesizer.speak("First reply", "done")
        await self.finish_stream()
        assert [event["type"] for event in self.events] == ["tts_audio"]

        self.response = httpx.Response(200, content=bytes(2400))
        await self.synthesizer.speak("Next reply", "done")
        await self.finish_stream()
        assert [(event["type"], event["speech_id"]) for event in self.events] == [
            ("tts_audio", 1),
            ("tts_stop", 1),
            ("tts_audio", 2),
            ("tts_done", 2),
        ]

    async def test_tts_events_never_carry_request_ids_or_trail_after_ended(
        self,
    ) -> None:
        """TTS playback outlives its request and may be stopped by a later one, so it must carry no request id."""
        token_a = REQUEST_ID.set("req-a")
        try:
            await self.gateway.broadcast({"type": "done", "answer": "First answer."})
            await self.gateway.broadcast({"type": "ended"})
        finally:
            REQUEST_ID.reset(token_a)
        await self.finish_stream()
        own_a = [
            event["type"] for event in self.events if event.get("request") == "req-a"
        ]
        assert own_a == ["done", "ended"]
        tts_events = [
            event
            for event in self.events
            if event["type"] in ("tts_audio", "tts_done", "tts_stop")
        ]
        assert tts_events
        assert all("request" not in event for event in tts_events)

        stream = PcmStream(b"\x00\x01", pause=True)
        self.response = httpx.Response(200, stream=stream)
        token_b = REQUEST_ID.set("req-b")
        try:
            await self.gateway.broadcast({"type": "done", "answer": "Second answer."})
            await asyncio.wait_for(stream.paused.wait(), timeout=5)
        finally:
            REQUEST_ID.reset(token_b)
        self.response = httpx.Response(200, content=bytes(2400))
        token_c = REQUEST_ID.set("req-c")
        try:
            await self.gateway.broadcast({"type": "done", "answer": "Third answer."})
        finally:
            REQUEST_ID.reset(token_c)
        await self.finish_stream()
        tts_stops = [event for event in self.events if event["type"] == "tts_stop"]
        assert len(tts_stops) == 2
        assert all("request" not in event for event in tts_stops)

    async def test_speech_started_is_skipped_when_stop_clears_speech_during_tts_cancel(
        self,
    ) -> None:
        """A concurrent stop during TTS cancellation must not leave a dangling speech_started."""
        stream = PcmStream(b"\x00\x01", pause=True)
        self.response = httpx.Response(200, stream=stream)
        await self.synthesizer.speak("Reading aloud", "done")
        await asyncio.wait_for(stream.paused.wait(), timeout=5)
        original_receive = self.receive_text
        stop_task: asyncio.Task[None] | None = None

        async def stop_on_tts_stop(text: str) -> None:
            nonlocal stop_task
            original_receive(text)
            if json.loads(text)["type"] == "tts_stop" and stop_task is None:
                stop_task = asyncio.create_task(self.gateway.stop("button"))
                await asyncio.sleep(0)
            else:
                pass

        self.socket.send_text.side_effect = stop_on_tts_stop
        await self.gateway.on_mic(array("h", [2000] * 2048).tobytes())
        assert stop_task is not None
        await asyncio.wait_for(stop_task, timeout=5)
        assert [event["type"] for event in self.events] == [
            "tts_audio",
            "tts_stop",
            "stopped",
        ]

    async def test_mic_restart_during_barge_in_announces_speech_once(self) -> None:
        """Restarting the microphone during cancellation announced the new utterance twice."""
        await self.synthesizer.speak("Reading aloud", "done")
        await self.finish_stream()
        loud = array("h", [2000] * 2048).tobytes()
        new_speech: asyncio.Task[None] | None = None

        async def restart_mic(text: str) -> None:
            nonlocal new_speech
            self.receive_text(text)
            if self.events[-1]["type"] == "tts_stop":
                await self.gateway.receive_mic_state({"active": False})
                await self.gateway.receive_mic_state({"active": True})
                new_speech = asyncio.create_task(self.gateway.on_mic(loud))
                await asyncio.sleep(0)
            else:
                pass

        self.socket.send_text.side_effect = restart_mic
        await self.gateway.on_mic(loud)
        assert new_speech is not None
        await asyncio.wait_for(new_speech, timeout=5)
        assert [event["type"] for event in self.events].count("speech_started") == 1

    async def test_speech_does_not_fall_back_to_executor_credentials(self) -> None:
        for tts_key in (None, "  "):
            env = {"EXECUTOR_API_KEY": "executor-only"}
            if tts_key is not None:
                env["TTS_API_KEY"] = tts_key
            else:
                pass
            with patch.dict(os.environ, env, clear=True):
                await self.synthesizer.speak("Hello", "done")
                await self.finish_stream()
        assert len(self.requests) == 2
        assert all("Authorization" not in request.headers for request in self.requests)


def test_only_a_cannot_failure_is_spoken() -> None:
    assert speech_text_for_event(
        {"type": "done", "status": "failed", "answer": "找不到按钮", "reason": "cannot"}
    ) == ("done", "找不到按钮")
    assert (
        speech_text_for_event(
            {"type": "done", "status": "failed", "answer": "Internal error"}
        )
        is None
    )
