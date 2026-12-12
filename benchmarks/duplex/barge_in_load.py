# SPDX-License-Identifier: Apache-2.0
"""Measure how fast a cascade stops a reply the user speaks over, with several realtime sessions at once.

Each session streams an open microphone over /v1/realtime. A turn plays a question clip, waits for the reply's first audio, and --barge-after-ms later plays a second clip over the reply. Reports per turn the reply's time to first audio from the end of the question, and from the first sample of the second clip: speech_started, the reply's response.done, and the last reply audio delta, plus the reply audio and text deltas that still arrived after it. A reply that ended before the second clip began reports was_reply_running false and is left out of the summary. Output is JSON lines, one per turn and then one summary with the 50th and 95th percentile over every session.
"""

import argparse
import asyncio
import base64
import json
import math
import time
from dataclasses import dataclass, field
from typing import Literal

import websockets

from benchmarks.realtime_turn_latency import (
    IGNORED_EVENTS,
    MAX_FRAME_BYTES,
    OUTPUT_BYTES_PER_SECOND,
    PLAYOUT_GAP_MS,
    RealtimeClient,
    read_pcm16,
    required_silence_ms,
)
from sglang_omni.serve.realtime.output import ResponseStatus

SUMMARY_FIELDS = (
    "speech_end_to_first_audio_ms",
    "barge_to_speech_started_ms",
    "barge_to_response_done_ms",
    "barge_to_last_audio_ms",
    "audio_after_barge_ms",
)


@dataclass(kw_only=True)
class Reply:
    """One response of the server: when its marks arrived and what it sent."""

    response_id: str
    first_audio_at_s: float | None = None
    last_audio_at_s: float | None = None
    done_at_s: float | None = None
    status: ResponseStatus | Literal[""] = ""
    reason: str = ""
    audio_bytes: int = 0
    audio_bytes_after_barge: int = 0
    text_deltas_after_barge: int = 0


@dataclass(kw_only=True)
class Turn:
    session: int
    turn: int
    replies: list[Reply] = field(default_factory=list)
    speech_end_at_s: float | None = None
    barge_start_at_s: float | None = None
    speech_started_after_barge_at_s: float | None = None


def milliseconds(later_at_s: float | None, earlier_at_s: float | None) -> int | None:
    if later_at_s is None or earlier_at_s is None:
        return None
    else:
        return round((later_at_s - earlier_at_s) * 1000)


async def measure_turn(
    client: RealtimeClient,
    question_pcm: bytes,
    barge_pcm: bytes,
    barge_after_ms: int,
    turn_timeout_s: float,
    turn: Turn,
) -> dict[str, int | float | str | bool | None]:
    """Play the question, speak over its reply, and wait until the reply to the second clip has played out or the turn times out."""
    client.unsent_pcm = question_pcm
    barge_packet_index: int | None = None
    is_user_speaking = False
    heard_until_at_s = 0.0
    deadline_at_s = time.perf_counter() + turn_timeout_s
    is_timed_out = False
    while True:
        remaining_s = deadline_at_s - time.perf_counter()
        if remaining_s <= 0:
            is_timed_out = True
            break
        else:
            pass
        try:
            event = await asyncio.wait_for(client.recv(), timeout=remaining_s)
        except TimeoutError:
            is_timed_out = True
            break
        now_s = time.perf_counter()
        event_type = event["type"]
        first_reply = turn.replies[0] if turn.replies else None
        if (
            barge_packet_index is None
            and first_reply is not None
            and first_reply.first_audio_at_s is not None
            and first_reply.done_at_s is None
            and now_s >= first_reply.first_audio_at_s + barge_after_ms / 1000
        ):
            barge_packet_index = len(client.sent_at)
            client.unsent_pcm = barge_pcm
        elif (
            barge_packet_index is not None
            and turn.barge_start_at_s is None
            and len(client.sent_at) > barge_packet_index
        ):
            turn.barge_start_at_s = client.sent_at[barge_packet_index][1]
        else:
            pass
        if event_type in IGNORED_EVENTS:
            pass
        elif event_type == "input_audio_buffer.speech_started":
            is_user_speaking = True
            if turn.barge_start_at_s is not None:
                turn.speech_started_after_barge_at_s = (
                    turn.speech_started_after_barge_at_s or now_s
                )
            else:
                pass
        elif event_type == "input_audio_buffer.speech_stopped":
            is_user_speaking = False
            if barge_packet_index is None:
                turn.speech_end_at_s = client.sent_time_of(event["audio_end_ms"])
            else:
                pass
        elif event_type == "response.created":
            # Ignore a late reply created for the previous turn before this turn's question has ended.
            if turn.speech_end_at_s is not None:
                turn.replies.append(Reply(response_id=event["response"]["id"]))
            else:
                pass
        elif event_type in (
            "response.output_audio.delta",
            "response.output_text.delta",
        ):
            reply = next(
                (
                    candidate
                    for candidate in turn.replies
                    if candidate.response_id == event["response_id"]
                ),
                None,
            )
            is_after_barge = turn.barge_start_at_s is not None and reply is first_reply
            if reply is None:
                pass
            elif event_type == "response.output_text.delta":
                reply.text_deltas_after_barge += 1 if is_after_barge else 0
            else:
                size = len(base64.b64decode(event["delta"]))
                reply.first_audio_at_s = reply.first_audio_at_s or now_s
                reply.last_audio_at_s = now_s
                reply.audio_bytes += size
                reply.audio_bytes_after_barge += size if is_after_barge else 0
        elif event_type == "response.done":
            reply = next(
                (
                    candidate
                    for candidate in turn.replies
                    if candidate.response_id == event["response"]["id"]
                ),
                None,
            )
            if reply is None:
                pass
            else:
                reply.done_at_s = now_s
                reply.status = event["response"]["status"]
                reply.reason = event["response"]["status_details"]["reason"]
                if reply.status == "completed" and reply.first_audio_at_s is not None:
                    heard_until_at_s = max(
                        heard_until_at_s,
                        reply.first_audio_at_s
                        + reply.audio_bytes / OUTPUT_BYTES_PER_SECOND,
                    )
                else:
                    pass
        else:
            pass
        is_settled = (
            not client.unsent_pcm
            and not is_user_speaking
            and bool(turn.replies)
            and all(reply.done_at_s is not None for reply in turn.replies)
            and now_s >= heard_until_at_s + PLAYOUT_GAP_MS / 1000
        )
        # A reply that was spoken over is followed by the reply to the second clip; one that ended first has no second clip.
        if is_settled and (barge_packet_index is None or len(turn.replies) > 1):
            break
        elif now_s > deadline_at_s:
            is_timed_out = True
            break
        else:
            pass
    first_reply = turn.replies[0] if turn.replies else None
    was_reply_running = (
        first_reply is not None
        and turn.barge_start_at_s is not None
        and (
            first_reply.done_at_s is None
            or first_reply.done_at_s > turn.barge_start_at_s
        )
    )
    return {
        "session": turn.session,
        "turn": turn.turn,
        "was_reply_running": was_reply_running,
        "is_timed_out": is_timed_out,
        "status": "" if first_reply is None else first_reply.status,
        "reason": "" if first_reply is None else first_reply.reason,
        "speech_end_to_first_audio_ms": milliseconds(
            None if first_reply is None else first_reply.first_audio_at_s,
            turn.speech_end_at_s,
        ),
        "barge_to_speech_started_ms": milliseconds(
            turn.speech_started_after_barge_at_s, turn.barge_start_at_s
        ),
        "barge_to_response_done_ms": milliseconds(
            None if first_reply is None else first_reply.done_at_s,
            turn.barge_start_at_s,
        ),
        "barge_to_last_audio_ms": milliseconds(
            None if first_reply is None else first_reply.last_audio_at_s,
            turn.barge_start_at_s,
        ),
        "audio_after_barge_ms": (
            None
            if first_reply is None
            else round(
                first_reply.audio_bytes_after_barge / OUTPUT_BYTES_PER_SECOND * 1000
            )
        ),
        "text_deltas_after_barge": (
            None if first_reply is None else first_reply.text_deltas_after_barge
        ),
    }


async def run_session(
    url: str,
    session: int,
    start_delay_s: float,
    question_pcm: bytes,
    barge_pcm: bytes,
    turns: int,
    barge_after_ms: int,
    instructions: str,
    silence_ms: int,
    turn_timeout_s: float,
) -> list[dict[str, int | float | str | bool | None]]:
    await asyncio.sleep(start_delay_s)
    results: list[dict[str, int | float | str | bool | None]] = []
    async with websockets.connect(url, max_size=MAX_FRAME_BYTES) as websocket:
        client = RealtimeClient(websocket)
        await client.wait_for("session.created")
        await client.configure(instructions, silence_ms)
        async with asyncio.TaskGroup() as tasks:
            microphone = tasks.create_task(client.stream_microphone())
            for index in range(turns):
                result = await measure_turn(
                    client,
                    question_pcm,
                    barge_pcm,
                    barge_after_ms,
                    turn_timeout_s,
                    Turn(session=session, turn=index),
                )
                print(json.dumps(result, ensure_ascii=False), flush=True)
                results.append(result)
                # Stop this session after a timed-out turn so a lingering reply cannot skew later turns.
                if result["is_timed_out"]:
                    break
                else:
                    pass
            microphone.cancel()
        await client.send("session.close")
        await client.wait_for("session.closed")
    return results


def percentile(values: list[int], fraction: float) -> int | None:
    """The nearest-rank percentile; None without values."""
    if values:
        ordered = sorted(values)
        index = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
        return ordered[index]
    else:
        return None


async def run(arguments: argparse.Namespace) -> None:
    silence_s = required_silence_ms("server_vad", arguments.silence_ms, "medium") / 1000
    question_pcm = read_pcm16(arguments.question_audio, silence_s)
    barge_pcm = read_pcm16(arguments.barge_audio, silence_s)
    per_session = await asyncio.gather(
        *(
            run_session(
                arguments.url,
                session,
                session * arguments.stagger_ms / 1000,
                question_pcm,
                barge_pcm,
                arguments.turns,
                arguments.barge_after_ms,
                arguments.instructions,
                arguments.silence_ms,
                arguments.turn_timeout_s,
            )
            for session in range(arguments.sessions)
        )
    )
    results = [result for session in per_session for result in session]
    measured = [result for result in results if result["was_reply_running"]]
    summary: dict[str, int | float | str | None] = {
        "label": arguments.label,
        "sessions": arguments.sessions,
        "turns": len(results),
        "turns_spoken_over": len(measured),
        "turns_timed_out": sum(bool(result["is_timed_out"]) for result in results),
    }
    for name in SUMMARY_FIELDS:
        values = [
            int(result[name])
            for result in (
                results if name == "speech_end_to_first_audio_ms" else measured
            )
            if result[name] is not None
        ]
        summary[f"{name}_p50"] = percentile(values, 0.5)
        summary[f"{name}_p95"] = percentile(values, 0.95)
    print(json.dumps({"summary": summary}, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="ws://127.0.0.1:8000/v1/realtime")
    parser.add_argument(
        "--question-audio", required=True, help="16 kHz mono PCM16 WAV of a question."
    )
    parser.add_argument(
        "--barge-audio",
        required=True,
        help="16 kHz mono PCM16 WAV spoken over the reply, such as: stop, wait a moment.",
    )
    parser.add_argument("--sessions", type=int, default=8)
    parser.add_argument("--turns", type=int, default=10, help="Turns per session.")
    parser.add_argument(
        "--barge-after-ms",
        type=int,
        default=300,
        help="How long after the reply's first audio the second clip starts; short enough that the model is still writing.",
    )
    parser.add_argument(
        "--stagger-ms",
        type=int,
        default=250,
        help="Delay between session starts, so the sessions do not move in step.",
    )
    parser.add_argument("--silence-ms", type=int, default=800)
    parser.add_argument("--turn-timeout-s", type=float, default=90)
    parser.add_argument(
        "--label",
        default="",
        help="Copied to the summary, such as the server's partial_call_window_ms.",
    )
    parser.add_argument(
        "--instructions",
        default="Answer with a detailed spoken explanation of at least 150 words.",
        help="Session instructions; a long reply keeps the model writing while the second clip arrives. An empty string keeps the server's own system prompt.",
    )
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
