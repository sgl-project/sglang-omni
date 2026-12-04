# SPDX-License-Identifier: Apache-2.0
"""Measure turn-based latency over the native /v1/realtime protocol with server or semantic VAD.

Streams one input at real time for a whole session, as an open microphone does: each of N turns plays a 16 kHz mono PCM16 WAV into it and silence fills the rest. A turn lasts until its reply has played out, which is the reply's audio length after its first audio delta plus PLAYOUT_GAP_MS. Reports per turn, from the moment the client sent the last speech sample: speech_stopped, response.created, first text delta, first audio delta, the arrival of 100 ms and 300 ms of reply audio, the reply's first sglang.output_chunk (such as an avatar's jpeg_frame), input transcription completed and response.done, plus reply audio seconds (24 kHz PCM16), the reply's status and reason from response.done, the user transcript, the reply text and the turn's WAV path. A WAV whose pause outlasts the turn detection's wait reaches the server as several speech segments. Its turn reports the reply to the last segment, and premature_replies counts the replies to the earlier ones. The timed reply is the segment's first response. Output is JSON lines.
"""

import argparse
import asyncio
import base64
import itertools
import json
import time
import uuid
import wave
from dataclasses import dataclass
from typing import Literal

import websockets
from websockets.asyncio.client import ClientConnection

from sglang_omni.audio.semantic_vad import SemanticVADConfig

INPUT_SAMPLE_RATE = 16000
OUTPUT_BYTES_PER_SECOND = 24000 * 2
PACKET_MS = 100
PACKET_BYTES = INPUT_SAMPLE_RATE * PACKET_MS // 1000 * 2
RECV_TIMEOUT_S = 180
MAX_FRAME_BYTES = 16 * 1024 * 1024
IGNORED_EVENTS = ("sglang.unit.done", "sglang.input_audio.accepted")
JITTER_BUFFER_SIZES_MS = (100, 300)
# Note (evanderfan): the last speech frame can end past the WAV, so the detector's wait alone left the turn open.
SILENCE_MARGIN_MS = 2 * PACKET_MS
# Note (wenyao): a listener starts to speak about this long after a reply ends.
PLAYOUT_GAP_MS = 300

TurnDetectionType = Literal["server_vad", "semantic_vad"]
Eagerness = Literal["low", "medium", "high", "auto"]


class RealtimeClient:
    """Native /v1/realtime client; audio seq continues across turns."""

    def __init__(self, websocket: ClientConnection) -> None:
        self.websocket = websocket
        self.next_seq = 0
        self.sent_bytes = 0
        self.sent_at: list[tuple[float, float]] = []
        self.unsent_pcm = b""

    async def send(self, event_type: str, **fields: object) -> None:
        await self.websocket.send(
            json.dumps({"type": event_type, "event_id": uuid.uuid4().hex, **fields})
        )

    async def recv(self) -> dict:
        event = json.loads(
            await asyncio.wait_for(self.websocket.recv(), RECV_TIMEOUT_S)
        )
        if event["type"] == "error":
            raise RuntimeError(event)
        else:
            return event

    async def wait_for(self, event_type: str) -> dict:
        deadline = time.monotonic() + RECV_TIMEOUT_S
        while time.monotonic() < deadline:
            event = await self.recv()
            if event["type"] == event_type:
                return event
            else:
                pass
        raise TimeoutError(f"{event_type} did not arrive")

    async def configure(
        self,
        instructions: str,
        silence_duration_ms: int,
        turn_detection_type: TurnDetectionType = "server_vad",
        eagerness: Eagerness = "medium",
    ) -> dict:
        """Ask for text and audio with the chosen turn detection; return the session.updated event."""
        turn_detection = (
            {"type": "semantic_vad", "eagerness": eagerness}
            if turn_detection_type == "semantic_vad"
            else {"type": "server_vad", "silence_duration_ms": silence_duration_ms}
        )
        session = {
            "output_modalities": ["text", "audio"],
            "audio": {"input": {"turn_detection": turn_detection}},
        }
        if instructions:
            session["instructions"] = instructions
        else:
            pass
        await self.send("session.update", session=session)
        return await self.wait_for("session.updated")

    async def send_audio(self, piece: bytes) -> None:
        start_ms = self.sent_bytes / 2 / INPUT_SAMPLE_RATE * 1000
        self.sent_at.append((start_ms, time.perf_counter()))
        await self.send(
            "input_audio_buffer.append",
            audio=base64.b64encode(piece).decode("ascii"),
            sglang={"seq": self.next_seq, "t_start_ms": start_ms},
        )
        self.next_seq += 1
        self.sent_bytes += len(piece)

    async def stream_audio(self, pcm: bytes) -> None:
        start = time.perf_counter()
        for index, offset in enumerate(range(0, len(pcm), PACKET_BYTES)):
            await asyncio.sleep(
                max(0.0, start + index * PACKET_MS / 1000 - time.perf_counter())
            )
            await self.send_audio(pcm[offset : offset + PACKET_BYTES])

    async def stream_microphone(self) -> None:
        """Send a packet every PACKET_MS until cancelled: the next piece of unsent_pcm, the clip being played, or silence."""
        start = time.perf_counter()
        for index in itertools.count():
            await asyncio.sleep(
                max(0.0, start + index * PACKET_MS / 1000 - time.perf_counter())
            )
            piece = self.unsent_pcm[:PACKET_BYTES]
            self.unsent_pcm = self.unsent_pcm[PACKET_BYTES:]
            await self.send_audio(piece.ljust(PACKET_BYTES, b"\0"))

    def sent_time_of(self, end_ms: float) -> float:
        """Wall-clock time when the packet holding the last sample before end_ms was sent."""
        last_sample_ms = end_ms - 1000 / INPUT_SAMPLE_RATE
        return next(
            sent
            for start_ms, sent in reversed(self.sent_at)
            if start_ms <= last_sample_ms
        )


def required_silence_ms(
    turn_detection_type: TurnDetectionType, silence_ms: int, eagerness: Eagerness
) -> int:
    """The trailing silence that ends a turn whatever its end-of-turn score; auto takes the longest preset."""
    if turn_detection_type == "server_vad":
        wait_ms = silence_ms
    elif eagerness == "auto":
        wait_ms = max(
            SemanticVADConfig.from_eagerness(preset).max_pause_ms
            for preset in ("low", "medium", "high")
        )
    else:
        wait_ms = SemanticVADConfig.from_eagerness(eagerness).max_pause_ms
    return wait_ms + SILENCE_MARGIN_MS


def read_pcm16(path: str, silence_s: float) -> bytes:
    """A 16 kHz mono PCM16 WAV followed by silence_s of silence."""
    with wave.open(path) as wav:
        if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) != (
            1,
            INPUT_SAMPLE_RATE,
            2,
        ):
            raise ValueError(
                f"{path} must be mono 16-bit PCM at {INPUT_SAMPLE_RATE} Hz"
            )
        else:
            pcm = wav.readframes(wav.getnframes())
    return pcm + bytes(int(INPUT_SAMPLE_RATE * silence_s) * 2)


@dataclass(kw_only=True)
class Segment:
    """One stretch of speech that turn detection ended: when its marks arrived, its transcript, and the response that answers it."""

    marks: dict[str, float]
    transcript: str = ""
    response_id: str | None = None
    audio_bytes: int = 0
    text: str = ""
    status: str = ""
    reason: str = ""


async def measure_turn(client: RealtimeClient, pcm: bytes, turn: int) -> dict:
    """Play one clip into the client's microphone and report the reply to its last speech segment once no response is running and every reply has played out; a reply to an earlier segment answered a pause inside the utterance and is only counted."""
    segments: list[Segment] = []
    # Note (wenyao): a response that no segment is waiting for, one the previous turn left open or the cascade's second prompt for one utterance, answers a spare segment and is dropped.
    answered = Segment(marks={})
    is_user_speaking = False
    heard_until = 0.0
    last_turn_event = time.perf_counter()
    client.unsent_pcm = pcm
    # Note (wenyao): the server acknowledges every packet (SessionRuntime.append) and the microphone never stops, so an event arrives every PACKET_MS and this loop sees the clip end and the reply play out.
    while not (
        not client.unsent_pcm
        and not is_user_speaking
        and segments
        and {"transcript", "done"} <= segments[-1].marks.keys()
        and "done" in answered.marks
        and time.perf_counter() >= heard_until + PLAYOUT_GAP_MS / 1000
    ):
        event = await client.recv()
        now = time.perf_counter()
        kind = event["type"]
        # Note (wenyao): acknowledgements and avatar frames arrive for as long as the microphone runs, so recv's timeout cannot catch a server that stopped answering the clip.
        if client.unsent_pcm or kind not in (*IGNORED_EVENTS, "sglang.output_chunk"):
            last_turn_event = now
        elif now - max(last_turn_event, heard_until) > RECV_TIMEOUT_S:
            raise TimeoutError(
                f"turn {turn}: no turn event for {RECV_TIMEOUT_S} s after its clip"
            )
        else:
            pass
        if kind in IGNORED_EVENTS:
            continue
        elif kind == "input_audio_buffer.speech_started":
            is_user_speaking = True
        elif kind == "input_audio_buffer.speech_stopped":
            is_user_speaking = False
            segments.append(
                Segment(
                    marks={
                        "speech_stopped": now,
                        "speech_end": client.sent_time_of(event["audio_end_ms"]),
                    }
                )
            )
        elif kind == "response.created":
            # Note (wenyao): the server transcribes and answers segments in the order they ended (UtteranceRecognizer, Dialog.respond_to_waiting), also when a slow transcript arrives after the next segment ended.
            answered = next(
                (segment for segment in segments if segment.response_id is None),
                Segment(marks={}),
            )
            answered.response_id = event["response"]["id"]
            answered.marks["response_created"] = now
        elif kind == "response.output_text.delta":
            answered.marks.setdefault("first_text", now)
        elif kind == "response.output_audio.delta":
            answered.marks.setdefault("first_audio", now)
            answered.audio_bytes += len(base64.b64decode(event["delta"]))
            for buffer_ms in JITTER_BUFFER_SIZES_MS:
                if answered.audio_bytes >= OUTPUT_BYTES_PER_SECOND * buffer_ms // 1000:
                    answered.marks.setdefault(f"audio_{buffer_ms}ms", now)
                else:
                    pass
        elif kind == "sglang.output_chunk":
            # Note (wenyao): idle frames carry no response_id, and an earlier reply's tail frames carry its id (SessionBridge.on_plugin_chunk).
            if event["response_id"] == answered.response_id:
                answered.marks.setdefault("first_frame", now)
            else:
                pass
        elif kind == "conversation.item.input_audio_transcription.completed":
            transcribed = next(
                segment for segment in segments if "transcript" not in segment.marks
            )
            transcribed.transcript = event["transcript"]
            transcribed.marks["transcript"] = now
        elif kind == "response.done":
            answered.marks["done"] = now
            answered.status = event["response"]["status"]
            answered.reason = event["response"]["status_details"]["reason"]
            # Note (wenyao): a listener hears a reply at real time from its first audio, however early the server finished sending it.
            heard_until = max(
                heard_until,
                answered.marks.get("first_audio", now)
                + answered.audio_bytes / OUTPUT_BYTES_PER_SECOND,
            )
            answered.text = next(
                (
                    part["text"]
                    for part in event["response"]["output"][0]["content"]
                    if part["type"] == "output_text"
                ),
                "",
            )
        else:
            pass
    marks = segments[-1].marks
    base = marks["speech_end"]
    since_speech_end_ms = {
        name: round((marks[name] - base) * 1000) if name in marks else None
        for name in (
            "speech_stopped",
            "response_created",
            "first_text",
            "first_audio",
            *(f"audio_{buffer_ms}ms" for buffer_ms in JITTER_BUFFER_SIZES_MS),
            "first_frame",
            "transcript",
            "done",
        )
    }
    return {
        "turn": turn,
        "speech_end_to_stopped_ms": since_speech_end_ms["speech_stopped"],
        "speech_end_to_response_created_ms": since_speech_end_ms["response_created"],
        "speech_end_to_first_text_ms": since_speech_end_ms["first_text"],
        "speech_end_to_first_audio_ms": since_speech_end_ms["first_audio"],
        **{
            f"speech_end_to_audio_{buffer_ms}ms_ms": since_speech_end_ms[
                f"audio_{buffer_ms}ms"
            ]
            for buffer_ms in JITTER_BUFFER_SIZES_MS
        },
        "speech_end_to_first_frame_ms": since_speech_end_ms["first_frame"],
        "speech_end_to_transcript_ms": since_speech_end_ms["transcript"],
        "speech_end_to_done_ms": since_speech_end_ms["done"],
        "audio_s": round(segments[-1].audio_bytes / OUTPUT_BYTES_PER_SECOND, 2),
        "status": segments[-1].status,
        "reason": segments[-1].reason,
        "premature_replies": sum(
            segment.response_id is not None for segment in segments[:-1]
        ),
        "transcript": " ".join(segment.transcript for segment in segments),
        "text": segments[-1].text,
    }


async def run(
    url: str,
    audio_paths: list[str],
    turns: int,
    instructions: str,
    silence_s: float,
    silence_ms: int,
    turn_detection_type: TurnDetectionType = "server_vad",
    eagerness: Eagerness = "medium",
) -> None:
    clips = [
        (audio_path, read_pcm16(audio_path, silence_s)) for audio_path in audio_paths
    ]
    async with websockets.connect(url, max_size=MAX_FRAME_BYTES) as websocket:
        client = RealtimeClient(websocket)
        created = await client.recv()
        if created["type"] != "session.created":
            raise RuntimeError(f"expected session.created, got {created['type']}")
        else:
            pass
        updated = await client.configure(
            instructions, silence_ms, turn_detection_type, eagerness
        )
        granted = updated["session"]["sglang"]["granted"]
        if granted.get("interaction") != "turn_based":
            raise RuntimeError(f"server did not grant turn_based: {granted}")
        else:
            pass
        async with asyncio.TaskGroup() as tasks:
            microphone = tasks.create_task(client.stream_microphone())
            for turn in range(turns):
                audio_path, pcm = clips[turn % len(clips)]
                result = await measure_turn(client, pcm, turn)
                result["audio"] = audio_path
                print(json.dumps(result, ensure_ascii=False), flush=True)
            microphone.cancel()
        await client.send("session.close")
        await client.wait_for("session.closed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="ws://127.0.0.1:8000/v1/realtime")
    parser.add_argument(
        "--audio",
        nargs="+",
        required=True,
        help="WAVs the turns play in order, starting over after the last.",
    )
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument(
        "--silence-s",
        type=float,
        default=None,
        help="Trailing silence appended to the WAV in each turn; at least the selected turn detection's longest wait.",
    )
    parser.add_argument(
        "--turn-detection",
        choices=("server_vad", "semantic_vad"),
        default="server_vad",
        help="Realtime turn_detection.type.",
    )
    parser.add_argument(
        "--silence-ms",
        type=int,
        default=800,
        help="Server VAD turn_detection.silence_duration_ms; ignored with semantic_vad.",
    )
    parser.add_argument(
        "--eagerness",
        choices=("low", "medium", "high", "auto"),
        default="medium",
        help="Semantic VAD turn_detection.eagerness; ignored with server_vad.",
    )
    parser.add_argument(
        "--instructions",
        default="Answer in one spoken English sentence of at most 25 words.",
        help="Session instructions; an empty string keeps the server's own system prompt.",
    )
    arguments = parser.parse_args()
    required_silence_s = (
        required_silence_ms(
            arguments.turn_detection, arguments.silence_ms, arguments.eagerness
        )
        / 1000
    )
    if arguments.silence_s is None:
        arguments.silence_s = required_silence_s
    elif arguments.silence_s < required_silence_s:
        parser.error(f"--silence-s must be at least {required_silence_s} s")
    else:
        pass
    asyncio.run(
        run(
            arguments.url,
            arguments.audio,
            arguments.turns,
            arguments.instructions,
            arguments.silence_s,
            arguments.silence_ms,
            arguments.turn_detection,
            arguments.eagerness,
        )
    )


if __name__ == "__main__":
    main()
