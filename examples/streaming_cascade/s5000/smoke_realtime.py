# SPDX-License-Identifier: Apache-2.0
"""Replay a spoken barge-in over the cascade's real WebSocket endpoint."""

import argparse
import asyncio
import base64
import json
import logging
import struct
import wave
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from websockets.legacy.client import connect

LOGGER = logging.getLogger(__name__)
INPUT_RATE_HZ = 16_000
BYTES_PER_SAMPLE = 2
PACKET_DURATION_SECONDS = 0.08
PACKET_BYTES = int(INPUT_RATE_HZ * PACKET_DURATION_SECONDS) * BYTES_PER_SAMPLE
PLAYBACK_BUFFER_SECONDS = 0.3
MIN_AUDIO_PEAK_TO_PEAK = 128


@asynccontextmanager
async def timeout_after(seconds: float):
    task = asyncio.current_task()
    if task is None:
        raise RuntimeError("timeout_after requires a running task")
    handle = asyncio.get_running_loop().call_later(seconds, task.cancel)
    try:
        yield
    except asyncio.CancelledError as exc:
        raise TimeoutError(f"operation timed out after {seconds}s") from exc
    finally:
        handle.cancel()


def require_audio_signal(label: str, pcm: bytes | bytearray) -> None:
    samples = struct.iter_unpack("<h", pcm)
    (initial,) = next(samples, (0,))
    low = high = initial
    for (sample,) in samples:
        low = min(low, sample)
        high = max(high, sample)
        if high - low >= MIN_AUDIO_PEAK_TO_PEAK:
            return
    raise RuntimeError(f"{label} has no audible PCM signal")


@dataclass
class Reply:
    item_id: str | None = None
    audio: bytearray = field(default_factory=bytearray)
    text: str = ""
    status: str | None = None
    first_audio_seconds: float | None = None
    playback_started_seconds: float | None = None
    playback_clock_seconds: float = 0.0
    played_seconds: float = 0.0
    is_playing: bool = False
    heard_characters: int | None = None
    playback_underruns: int = 0
    timed_intervals: int = 0

    def advance_playback(self, now_seconds: float, audio_bytes_per_second: int) -> None:
        received_seconds = len(self.audio) / audio_bytes_per_second
        # note (Codex): the browser rebuffers after underruns, so silence cannot advance the truncate cursor.
        if self.is_playing:
            self.played_seconds = min(
                received_seconds,
                self.played_seconds + now_seconds - self.playback_clock_seconds,
            )
            self.is_playing = self.played_seconds < received_seconds
            if not self.is_playing and self.status is None:
                self.playback_underruns += 1
        elif received_seconds - self.played_seconds >= PLAYBACK_BUFFER_SECONDS:
            self.is_playing = True
            self.playback_started_seconds = self.playback_started_seconds or now_seconds
        else:
            pass
        self.playback_clock_seconds = now_seconds


def read_input(path: Path) -> bytes:
    with wave.open(str(path), "rb") as source:
        if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (
            1,
            BYTES_PER_SAMPLE,
            INPUT_RATE_HZ,
        ):
            raise ValueError(f"{path} must be a 16 kHz mono PCM16 WAV")
        else:
            audio = source.readframes(source.getnframes())
    if not any(audio):
        raise ValueError(f"{path} contains no audio signal")
    else:
        return audio


def realtime_url(url: str) -> str:
    parts = urlsplit(url)
    schemes = {"http": "ws", "https": "wss", "ws": "ws", "wss": "wss"}
    if parts.scheme not in schemes or not parts.netloc:
        raise ValueError("--url must be an HTTP(S) base URL or a WebSocket URL")
    else:
        return urlunsplit(
            (
                schemes[parts.scheme],
                parts.netloc,
                parts.path.rstrip("/") or "/v1/realtime",
                parts.query,
                "",
            )
        )


async def replay(arguments: argparse.Namespace) -> None:
    first_audio = read_input(arguments.first_wav)
    second_audio = read_input(arguments.second_wav)
    loop = asyncio.get_running_loop()

    async with (
        timeout_after(arguments.timeout_seconds),
        connect(realtime_url(arguments.url), max_size=16 * 1024 * 1024) as websocket,
    ):
        created = json.loads(await websocket.recv())
        if created["type"] != "session.created":
            raise RuntimeError(f"Expected session.created, received {created}")
        else:
            LOGGER.info("session.created model=%s", created["session"]["model"])

        session = {"output_modalities": ["audio"]}
        if arguments.silence_duration_ms is not None:
            session["audio"] = {
                "input": {
                    "turn_detection": {
                        "type": "server_vad",
                        "silence_duration_ms": arguments.silence_duration_ms,
                    }
                }
            }
        else:
            pass
        await websocket.send(
            json.dumps(
                {"type": "session.update", "event_id": "update", "session": session}
            )
        )
        updated = json.loads(await websocket.recv())
        if updated["type"] != "session.updated":
            raise RuntimeError(f"Expected session.updated, received {updated}")
        else:
            granted = updated["session"]["sglang"]["granted"]
        if granted["interaction"] != "turn_based" or not granted["supports_truncate"]:
            raise RuntimeError(
                f"Expected a cascade with playback truncation, received {granted}"
            )
        elif granted["input_audio_format"]["rate"] != INPUT_RATE_HZ:
            raise RuntimeError(
                f"Unexpected input format {granted['input_audio_format']}"
            )
        elif granted.get("rejections"):
            raise RuntimeError(f"Realtime settings rejected: {granted['rejections']}")
        else:
            output_rate_hz = granted["output_audio_format"]["rate"]
            audio_bytes_per_second = output_rate_hz * BYTES_PER_SAMPLE

        start_seconds = loop.time()
        replies: dict[str, Reply] = {}
        user_item_ids: list[str] = []
        transcripts: dict[str, str] = {}
        first_reply = Reply()
        second_reply = Reply()
        barge_at_seconds: float | None = None
        second_speech_seconds: float | None = None
        first_audio_latency_seconds: float | None = None
        latest_speech_stop_seconds: float | None = None

        async def send_audio() -> None:
            nonlocal barge_at_seconds
            input_audio = first_audio
            offset_bytes = 0
            sequence = 0
            silence = bytes(PACKET_BYTES)
            deadline_seconds = loop.time()
            while second_reply.status is None:
                now_seconds = loop.time()
                first_reply.advance_playback(now_seconds, audio_bytes_per_second)
                if (
                    barge_at_seconds is None
                    and first_reply.is_playing
                    and first_reply.playback_started_seconds is not None
                    and now_seconds - first_reply.playback_started_seconds
                    >= arguments.barge_delay_ms / 1000
                ):
                    if first_reply.status is not None or len(user_item_ids) != 1:
                        raise RuntimeError(
                            "The first reply ended or the first fixture split before barge-in"
                        )
                    else:
                        barge_at_seconds = now_seconds
                        input_audio = second_audio
                        offset_bytes = 0
                        LOGGER.info(
                            "Sending second utterance at %.3f s",
                            now_seconds - start_seconds,
                        )
                else:
                    pass
                if offset_bytes < len(input_audio):
                    packet = input_audio[offset_bytes : offset_bytes + PACKET_BYTES]
                    offset_bytes += PACKET_BYTES
                    packet = packet.ljust(PACKET_BYTES, b"\x00")
                else:
                    packet = silence
                await websocket.send(
                    json.dumps(
                        {
                            "type": "input_audio_buffer.append",
                            "event_id": f"input-{sequence}",
                            "audio": base64.b64encode(packet).decode("ascii"),
                            "sglang": {
                                "seq": sequence,
                                "t_start_ms": sequence * PACKET_DURATION_SECONDS * 1000,
                            },
                        }
                    )
                )
                sequence += 1
                deadline_seconds += PACKET_DURATION_SECONDS
                await asyncio.sleep(max(0.0, deadline_seconds - loop.time()))
            await websocket.send(
                json.dumps({"type": "sglang.input_audio.end", "event_id": "end"})
            )

        async def receive_events() -> None:
            nonlocal second_speech_seconds, first_audio_latency_seconds, latest_speech_stop_seconds
            async for message in websocket:
                event = json.loads(message)
                event_type = event["type"]
                now_seconds = loop.time()

                if event_type == "error":
                    raise RuntimeError(f"Realtime error {event['error']}")
                elif event_type == "input_audio_buffer.speech_started":
                    user_item_ids.append(event["item_id"])
                    LOGGER.info(
                        "speech_started %s at %.3f s",
                        event["item_id"],
                        now_seconds - start_seconds,
                    )
                    if len(user_item_ids) == 2 and barge_at_seconds is not None:
                        second_speech_seconds = now_seconds
                    elif len(user_item_ids) > 1:
                        raise RuntimeError("Speech fixture split into extra utterances")
                    else:
                        pass
                elif event_type == "input_audio_buffer.speech_stopped":
                    latest_speech_stop_seconds = now_seconds
                elif (
                    event_type
                    == "conversation.item.input_audio_transcription.completed"
                ):
                    transcripts[event["item_id"]] = event["transcript"]
                    LOGGER.info(
                        "transcript %s %r", event["item_id"], event["transcript"]
                    )
                elif event_type == "response.created":
                    response_id = event["response"]["id"]
                    if not replies:
                        replies[response_id] = first_reply
                    elif len(replies) == 1 and first_reply.status == "cancelled":
                        replies[response_id] = second_reply
                    else:
                        raise RuntimeError(f"Unexpected response {response_id}")
                    LOGGER.info("response.created %s", response_id)
                elif event_type == "response.output_audio.delta":
                    reply = replies[event["response_id"]]
                    if reply.status is not None:
                        raise RuntimeError(
                            f"Audio arrived after response.done for {event['response_id']}"
                        )
                    else:
                        reply.item_id = event["item_id"]
                    if reply.first_audio_seconds is None:
                        reply.first_audio_seconds = now_seconds
                        if (
                            reply is first_reply
                            and latest_speech_stop_seconds is not None
                        ):
                            first_audio_latency_seconds = (
                                now_seconds - latest_speech_stop_seconds
                            )
                        else:
                            pass
                        LOGGER.info(
                            "first audio %s at %.3f s",
                            event["response_id"],
                            now_seconds - start_seconds,
                        )
                    else:
                        pass
                    reply.advance_playback(now_seconds, audio_bytes_per_second)
                    audio = base64.b64decode(event["delta"], validate=True)
                    if not audio or len(audio) % BYTES_PER_SAMPLE:
                        raise RuntimeError(
                            f"Invalid PCM16 frame for {event['response_id']}"
                        )
                    else:
                        reply.audio.extend(audio)
                    reply.advance_playback(now_seconds, audio_bytes_per_second)
                elif event_type == "sglang.response.progress":
                    if "audio_start_ms" in event:
                        reply = replies[event["response_id"]]
                        sent_ms = len(reply.audio) * 1000 / audio_bytes_per_second
                        if arguments.require_word_timing and not (
                            event.get("aligned") is True
                            and 0 <= event["text_start"] < event["text_end"]
                            and sent_ms <= event["audio_start_ms"] < event["audio_ms"]
                        ):
                            raise RuntimeError(
                                f"Invalid or late timing at {sent_ms:.1f} ms: {event}"
                            )
                        reply.timed_intervals += 1
                    if arguments.trace_timing:
                        LOGGER.info(
                            "anchor response=%s received_s=%.3f text_start=%s text_end=%d "
                            "audio_start_ms=%s audio_ms=%.1f aligned=%s",
                            event["response_id"],
                            now_seconds - start_seconds,
                            event.get("text_start"),
                            event["text_end"],
                            event.get("audio_start_ms"),
                            event["audio_ms"],
                            event.get("aligned", False),
                        )
                elif event_type == "response.output_audio_transcript.done":
                    replies[event["response_id"]].text = event["transcript"]
                elif event_type == "sglang.response.heard":
                    reply = replies[event["response_id"]]
                    reply.heard_characters = event["text_end"]
                    LOGGER.info(
                        "heard %s text_end=%d text=%r",
                        event["response_id"],
                        reply.heard_characters,
                        reply.text[: reply.heard_characters],
                    )
                elif event_type == "response.done":
                    response = event["response"]
                    reply = replies[response["id"]]
                    reply.status = response["status"]
                    reason = response["status_details"]["reason"]
                    LOGGER.info(
                        "response.done %s status=%s reason=%s text=%r",
                        response["id"],
                        reply.status,
                        reason,
                        reply.text,
                    )
                    if reply is first_reply:
                        if (
                            reply.status != "cancelled"
                            or reason != "interrupted"
                            or second_speech_seconds is None
                            or reply.item_id is None
                            or not any(reply.audio)
                        ):
                            raise RuntimeError(
                                "The first live audio reply was not cancelled by the second utterance"
                            )
                        else:
                            reply.advance_playback(now_seconds, audio_bytes_per_second)
                            played_ms = int(reply.played_seconds * 1000)
                            await websocket.send(
                                json.dumps(
                                    {
                                        "type": "conversation.item.truncate",
                                        "event_id": "truncate",
                                        "item_id": reply.item_id,
                                        "content_index": 0,
                                        "audio_end_ms": played_ms,
                                    }
                                )
                            )
                            LOGGER.info(
                                "truncate %s played_ms=%d speech_start_to_cancel_ms=%.0f",
                                reply.item_id,
                                played_ms,
                                1000 * (now_seconds - second_speech_seconds),
                            )
                    elif (
                        reply.status != "completed"
                        or reason != "stop"
                        or not any(reply.audio)
                    ):
                        raise RuntimeError(
                            "The second reply did not complete with audible audio"
                        )
                    else:
                        pass
                elif event_type == "sglang.input_audio.drained":
                    await websocket.send(
                        json.dumps({"type": "session.close", "event_id": "close"})
                    )
                elif event_type == "session.closed":
                    if event["reason"] == "client_closed" and second_reply.status:
                        return
                    else:
                        raise RuntimeError(
                            f"Session ended before the replay finished: {event}"
                        )
                else:
                    pass
            raise RuntimeError("WebSocket closed before input drain and session.close")

        tasks = {
            asyncio.create_task(send_audio()),
            asyncio.create_task(receive_events()),
        }
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        for task in done:
            task.result()
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)

    if len(user_item_ids) != 2 or not all(
        transcripts.get(item_id) for item_id in user_item_ids
    ):
        raise RuntimeError(
            f"Expected two final user transcripts, received {transcripts}"
        )
    elif arguments.require_heard and first_reply.heard_characters is None:
        raise RuntimeError("The server did not confirm playback truncation")
    elif arguments.require_word_timing and not (
        first_reply.timed_intervals and second_reply.timed_intervals
    ):
        raise RuntimeError("Expected word intervals in both audio replies")
    else:
        first_transcript, second_transcript = (
            transcripts[item_id] for item_id in user_item_ids
        )
    require_audio_signal("Interrupted reply", first_reply.audio)
    require_audio_signal("Completed reply", second_reply.audio)
    for label, expected, actual in (
        ("first transcript", arguments.expect_first_transcript, first_transcript),
        ("second transcript", arguments.expect_second_transcript, second_transcript),
        ("second reply", arguments.expect_second_reply, second_reply.text),
    ):
        if expected and expected.casefold() not in actual.casefold():
            raise RuntimeError(f"Expected {expected!r} in {label}, received {actual!r}")
        else:
            pass

    if arguments.output_dir is not None:
        arguments.output_dir.mkdir(parents=True, exist_ok=True)
        for filename, reply in (
            ("first-interrupted.wav", first_reply),
            ("second-completed.wav", second_reply),
        ):
            with wave.open(str(arguments.output_dir / filename), "wb") as output:
                output.setparams(
                    (1, BYTES_PER_SAMPLE, output_rate_hz, 0, "NONE", "not compressed")
                )
                output.writeframes(reply.audio)
    else:
        pass

    if arguments.trace_timing:
        LOGGER.info(
            "simulated_playback_underruns first=%d second=%d",
            first_reply.playback_underruns,
            second_reply.playback_underruns,
        )
    LOGGER.info(
        "PASS cascade_realtime first_audio_latency_s=%s first_audio_bytes=%d second_audio_bytes=%d heard_characters=%s",
        first_audio_latency_seconds,
        len(first_reply.audio),
        len(second_reply.audio),
        first_reply.heard_characters,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "first_wav", type=Path, help="A spoken request for a long reply"
    )
    parser.add_argument("second_wav", type=Path, help="A spoken interruption")
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--timeout-seconds", type=float, default=90)
    parser.add_argument("--barge-delay-ms", type=int, default=200)
    parser.add_argument("--silence-duration-ms", type=int)
    parser.add_argument("--expect-first-transcript")
    parser.add_argument("--expect-second-transcript")
    parser.add_argument("--expect-second-reply")
    parser.add_argument("--require-heard", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--trace-timing", action="store_true")
    parser.add_argument(
        "--require-word-timing",
        action="store_true",
        help="Require valid word intervals before their associated audio",
    )
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    asyncio.run(replay(parser.parse_args()))


if __name__ == "__main__":
    main()
