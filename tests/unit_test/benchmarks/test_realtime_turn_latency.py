# SPDX-License-Identifier: Apache-2.0
"""Per-turn marks, input pacing and session.update of benchmarks/realtime_turn_latency.py against scripted server events."""

import asyncio
import base64
import contextlib
import json
import wave
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from benchmarks.realtime_turn_latency import (
    INPUT_SAMPLE_RATE,
    PACKET_MS,
    RECV_TIMEOUT_S,
    RealtimeClient,
    measure_turn,
    run,
)

CLIP = bytes(2)
CLIP_SENT = {"type": "sglang.input_audio.accepted"}
SPEECH_RESUMED = {"type": "input_audio_buffer.speech_started"}
REAL_SLEEP = asyncio.sleep
ENDPOINT_PACKETS = 3
REPLY_MS = 2000


class ScriptedClient(RealtimeClient):
    """Server events at scripted times, for a clip that plays from time zero and is still being sent until CLIP_SENT, the acknowledgement of its last packet, arrives."""

    def __init__(self, events: list[tuple[float, dict]]) -> None:
        super().__init__(websocket=RecordingWebSocket())
        self.events = list(events)
        self.now = 0.0

    async def recv(self) -> dict:
        self.now, event = self.events.pop(0)
        if event is CLIP_SENT:
            self.unsent_pcm = b""
        else:
            pass
        return event

    def sent_time_of(self, end_ms: float) -> float:
        return end_ms / 1000


@dataclass(kw_only=True)
class Packet:
    arrived_at: float
    start_ms: float
    is_speech: bool


class ListeningServer:
    def __init__(self) -> None:
        self.now = 0.0
        self.packets: list[Packet] = []
        self.first_audio_times: list[float] = []
        self.speech_end_ms = 0.0
        self.silent_packets = ENDPOINT_PACKETS
        self.outbox: asyncio.Queue[dict] = asyncio.Queue()
        self.outbox.put_nowait({"type": "session.created"})

    async def sleep(self, delay_s: float) -> None:
        # Note (wenyao): long enough for the client's reader to take every event of the last packet before the clock moves.
        for _ in range(100):
            await REAL_SLEEP(0)
        self.now += delay_s

    async def recv(self) -> str:
        return json.dumps(await self.outbox.get())

    async def send(self, message: str) -> None:
        event = json.loads(message)
        if event["type"] == "session.update":
            granted = {"granted": {"interaction": "turn_based"}}
            self.outbox.put_nowait(
                {"type": "session.updated", "session": {"sglang": granted}}
            )
        elif event["type"] == "input_audio_buffer.append":
            start_ms = event["sglang"]["t_start_ms"]
            is_speech = any(base64.b64decode(event["audio"]))
            self.packets.append(
                Packet(arrived_at=self.now, start_ms=start_ms, is_speech=is_speech)
            )
            self.outbox.put_nowait({"type": "sglang.input_audio.accepted"})
            if is_speech:
                self.speech_end_ms = start_ms + PACKET_MS
                self.silent_packets = 0
            else:
                self.silent_packets += 1
            if self.silent_packets == ENDPOINT_PACKETS:
                self.first_audio_times.append(self.now)
                for turn_event in (
                    speech_stopped(self.speech_end_ms),
                    transcribed("Hello."),
                    reply_created(f"resp_{len(self.first_audio_times)}"),
                    audio_delta(REPLY_MS),
                    reply_done("Hi."),
                ):
                    self.outbox.put_nowait(turn_event)
            else:
                pass
        else:
            self.outbox.put_nowait({"type": "session.closed"})


class RecordingWebSocket:
    def __init__(self) -> None:
        self.sent: list[dict] = []

    async def send(self, message: str) -> None:
        self.sent.append(json.loads(message))

    async def recv(self) -> str:
        return json.dumps({"type": "session.updated", "session": {}})


def audio_delta(ms: int) -> dict:
    return {
        "type": "response.output_audio.delta",
        "delta": base64.b64encode(bytes(48 * ms)).decode(),
    }


def frame(response_id: str | None) -> dict:
    return {
        "type": "sglang.output_chunk",
        "response_id": response_id,
        "format": "jpeg_frame",
    }


def speech_stopped(audio_end_ms: float) -> dict:
    return {"type": "input_audio_buffer.speech_stopped", "audio_end_ms": audio_end_ms}


def transcribed(transcript: str) -> dict:
    return {
        "type": "conversation.item.input_audio_transcription.completed",
        "transcript": transcript,
    }


def reply_created(response_id: str) -> dict:
    return {"type": "response.created", "response": {"id": response_id}}


def reply_done(text: str, status: str = "completed", reason: str = "stop") -> dict:
    return {
        "type": "response.done",
        "response": {
            "status": status,
            "status_details": {"reason": reason},
            "output": [{"content": [{"type": "output_text", "text": text}]}],
        },
    }


REPLY_CUT_BEFORE_ITS_TEXT = [(2.910, SPEECH_RESUMED), (2.912, reply_done(""))]
REPLY_SPOKEN_TO_ITS_END = [
    (2.925, {"type": "response.output_text.delta", "delta": "Which"}),
    (3.176, audio_delta(400)),
    (3.278, frame("resp_0")),
    (3.417, reply_done("Which airline?")),
    (4.000, frame(None)),
    (4.300, SPEECH_RESUMED),
]


def test_reply_marks_ignore_idle_and_previous_reply_frames(monkeypatch) -> None:
    client = ScriptedClient(
        [
            (10.10, frame(None)),
            (10.80, speech_stopped(10_000)),
            (11.00, reply_created("resp_turn")),
            (11.02, frame("resp_previous")),
            (11.05, frame(None)),
            (11.10, {"type": "response.output_text.delta", "delta": "Hi"}),
            (11.20, audio_delta(80)),
            (11.25, audio_delta(80)),
            (11.30, frame("resp_turn")),
            (11.40, audio_delta(200)),
            (11.50, frame("resp_turn")),
            (11.60, transcribed("hello")),
            (
                12.00,
                {
                    "type": "response.done",
                    "response": {
                        "status": "completed",
                        "status_details": {"reason": "stop"},
                        "output": [{"content": [{"type": "output_audio"}]}],
                    },
                },
            ),
        ]
    )
    monkeypatch.setattr("time.perf_counter", lambda: client.now)

    result = asyncio.run(measure_turn(client, b"", turn=0))

    expected = {
        "speech_end_to_response_created_ms": 1000,
        "speech_end_to_first_text_ms": 1100,
        "speech_end_to_first_audio_ms": 1200,
        "speech_end_to_audio_100ms_ms": 1250,
        "speech_end_to_audio_300ms_ms": 1400,
        "speech_end_to_first_frame_ms": 1300,
    }
    assert {key: result[key] for key in expected} == expected


@pytest.mark.parametrize(
    "premature_reply",
    [REPLY_CUT_BEFORE_ITS_TEXT, REPLY_SPOKEN_TO_ITS_END],
    ids=["cut-before-its-text", "spoken-to-its-end"],
)
def test_clip_split_at_a_pause_reports_the_reply_to_its_last_segment(
    monkeypatch, premature_reply: list[tuple[float, dict]]
) -> None:
    """A pause longer than the endpoint wait splits a clip into two segments; the turn ended at the first segment's response.done, so the next turn read the second segment's events and every later turn was timed against the previous clip."""
    client = ScriptedClient(
        [
            (2.805, speech_stopped(2_000)),
            (2.840, transcribed("Book a flight to Shanghai.")),
            (2.845, reply_created("resp_0")),
            *premature_reply,
            (5.900, CLIP_SENT),
            (6.000, speech_stopped(5_000)),
            (6.040, transcribed("No, to Hangzhou.")),
            (6.050, reply_created("resp_1")),
            (6.070, frame("resp_0")),
            (6.130, {"type": "response.output_text.delta", "delta": "Hangzhou"}),
            (6.250, audio_delta(100)),
            (6.300, frame("resp_1")),
            (6.450, audio_delta(200)),
            (7.000, reply_done("Hangzhou it is.")),
        ]
    )
    monkeypatch.setattr("time.perf_counter", lambda: client.now)

    result = asyncio.run(measure_turn(client, CLIP, turn=0))

    assert result == {
        "turn": 0,
        "speech_end_to_stopped_ms": 1000,
        "speech_end_to_response_created_ms": 1050,
        "speech_end_to_first_text_ms": 1130,
        "speech_end_to_first_audio_ms": 1250,
        "speech_end_to_audio_100ms_ms": 1250,
        "speech_end_to_audio_300ms_ms": 1450,
        "speech_end_to_first_frame_ms": 1300,
        "speech_end_to_transcript_ms": 1040,
        "speech_end_to_done_ms": 2000,
        "audio_s": 0.3,
        "status": "completed",
        "reason": "stop",
        "premature_replies": 1,
        "transcript": "Book a flight to Shanghai. No, to Hangzhou.",
        "text": "Hangzhou it is.",
    }


def test_a_slow_transcript_and_its_reply_stay_with_their_own_segment(
    monkeypatch,
) -> None:
    """A transcript and a reply that arrived after the next segment's speech_stopped were credited to that segment, so the row timed the first segment's reply from the second segment's end."""
    client = ScriptedClient(
        [
            (2.805, speech_stopped(2_000)),
            (3.300, SPEECH_RESUMED),
            (5.900, CLIP_SENT),
            (6.000, speech_stopped(5_000)),
            (6.100, transcribed("Book a flight to Shanghai.")),
            (6.110, reply_created("resp_0")),
            (6.300, audio_delta(400)),
            (6.700, reply_done("Which airline?")),
            (6.710, transcribed("No, to Hangzhou.")),
            (6.720, reply_created("resp_1")),
            (6.900, audio_delta(300)),
            (7.600, reply_done("Hangzhou it is.")),
        ]
    )
    monkeypatch.setattr("time.perf_counter", lambda: client.now)

    result = asyncio.run(measure_turn(client, CLIP, turn=0))

    expected = {
        "speech_end_to_response_created_ms": 1720,
        "speech_end_to_first_audio_ms": 1900,
        "speech_end_to_transcript_ms": 1710,
        "speech_end_to_done_ms": 2600,
        "audio_s": 0.3,
        "transcript": "Book a flight to Shanghai. No, to Hangzhou.",
        "text": "Hangzhou it is.",
    }
    assert {key: result[key] for key in expected} == expected


def test_responses_that_answer_no_segment_of_the_clip_are_not_timed(
    monkeypatch,
) -> None:
    """A response the previous turn left running, and a second response to one segment such as the cascade's prompt repeated after a failed speech call, were timed as the turn's reply, and the next clip cut the second response off."""
    client = ScriptedClient(
        [
            (0.500, reply_created("resp_previous_turn")),
            (0.600, audio_delta(300)),
            (2.805, speech_stopped(2_000)),
            (2.840, transcribed("Hello.")),
            (2.845, reply_created("resp_0")),
            (2.900, reply_done("")),
            (2.950, reply_created("resp_follow_up")),
            (2.960, audio_delta(300)),
            (3.300, CLIP_SENT),
            (3.400, reply_done("Sorry?")),
            (3.500, frame(None)),
            (3.600, frame(None)),
        ]
    )
    monkeypatch.setattr("time.perf_counter", lambda: client.now)

    result = asyncio.run(measure_turn(client, CLIP, turn=0))

    expected = {
        "speech_end_to_response_created_ms": 845,
        "speech_end_to_first_audio_ms": None,
        "speech_end_to_done_ms": 900,
        "audio_s": 0.0,
    }
    assert {key: result[key] for key in expected} == expected
    assert client.now == 3.600


def test_a_failed_reply_reports_its_status_and_reason(monkeypatch) -> None:
    """A reply whose speech call failed got a row like any short reply, so analysis timed its first audio instead of counting a failure."""
    client = ScriptedClient(
        [
            (2.805, speech_stopped(2_000)),
            (2.840, transcribed("Hello.")),
            (2.845, reply_created("resp_0")),
            (2.960, audio_delta(200)),
            (3.000, reply_done("Hi", status="failed", reason="speech_error")),
            (3.100, reply_created("resp_follow_up")),
            (3.150, audio_delta(300)),
            (3.300, CLIP_SENT),
            (3.500, reply_done("Sorry?")),
            (3.800, frame(None)),
        ]
    )
    monkeypatch.setattr("time.perf_counter", lambda: client.now)

    result = asyncio.run(measure_turn(client, CLIP, turn=0))

    assert (result["status"], result["reason"]) == ("failed", "speech_error")


def test_turn_fails_when_the_server_never_hears_its_clip(monkeypatch) -> None:
    """The server acknowledges every packet of an open microphone, so a clip that turn detection did not hear kept the run waiting for ever. The wait is counted from the clip's end, since a clip can be longer than the timeout."""
    clip_s = RECV_TIMEOUT_S + 20
    client = ScriptedClient(
        [
            (clip_s - 0.100, frame(None)),
            (clip_s, CLIP_SENT),
            (clip_s + RECV_TIMEOUT_S - 1, frame(None)),
            (clip_s + RECV_TIMEOUT_S + 1, CLIP_SENT),
        ]
    )
    monkeypatch.setattr("time.perf_counter", lambda: client.now)

    with pytest.raises(TimeoutError):
        asyncio.run(measure_turn(client, CLIP, turn=0))
    assert not client.events


def run_against_listening_server(
    monkeypatch, tmp_path: Path, turns: int
) -> ListeningServer:
    clip_path = tmp_path / "clip.wav"
    with wave.open(str(clip_path), "wb") as clip:
        clip.setparams((1, 2, INPUT_SAMPLE_RATE, 0, "NONE", "not compressed"))
        # Note (wenyao): one and a half packets of speech, so the clip ends inside a packet.
        clip.writeframes(b"\x01\x00" * (INPUT_SAMPLE_RATE * 3 * PACKET_MS // 2000))
    server = ListeningServer()

    @contextlib.asynccontextmanager
    async def connect(url: str, max_size: int) -> AsyncIterator[ListeningServer]:
        yield server

    monkeypatch.setattr("websockets.connect", connect)
    monkeypatch.setattr("asyncio.sleep", server.sleep)
    monkeypatch.setattr("time.perf_counter", lambda: server.now)
    asyncio.run(
        run(
            "ws://server",
            [str(clip_path)],
            turns=turns,
            instructions="",
            silence_s=0.5,
            silence_ms=300,
        )
    )
    return server


def test_speech_that_ends_on_a_packet_boundary_is_timed_from_its_last_packet(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    """The server reports where the last speech frame ends; when that end fell on a packet boundary, the row was timed from the next packet, which holds only silence, so every mark came out one packet short."""
    run_against_listening_server(monkeypatch, tmp_path, turns=1)

    row = json.loads(capsys.readouterr().out)
    assert row["speech_end_to_stopped_ms"] == ENDPOINT_PACKETS * PACKET_MS


def test_next_clip_waits_for_the_reply_to_play_out_on_an_unbroken_stream(
    monkeypatch, tmp_path: Path
) -> None:
    """The client sent no audio while it waited for a reply and started the next clip at response.done, so the input timeline fell behind the wall clock and an avatar, which draws on that timeline, showed the next reply's first frame seconds after its audio."""
    server = run_against_listening_server(monkeypatch, tmp_path, turns=2)

    first_reply_at = server.first_audio_times[0]
    second_clip_at = next(
        packet.arrived_at
        for packet in server.packets
        if packet.is_speech and packet.arrived_at > first_reply_at
    )
    assert second_clip_at >= first_reply_at + REPLY_MS / 1000
    assert [packet.start_ms for packet in server.packets] == pytest.approx(
        [packet.arrived_at * 1000 for packet in server.packets]
    )


@pytest.mark.parametrize(
    ("instructions", "sent_instructions"), [("", None), ("Be brief.", "Be brief.")]
)
def test_session_update_omits_empty_instructions(
    instructions: str, sent_instructions: str | None
) -> None:
    """An empty --instructions went out as instructions "", which replaced the deployment's system prompt with an empty one."""
    websocket = RecordingWebSocket()

    asyncio.run(
        RealtimeClient(websocket).configure(instructions, silence_duration_ms=800)
    )

    assert websocket.sent[0]["session"].get("instructions") == sent_instructions
