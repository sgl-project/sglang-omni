# SPDX-License-Identifier: Apache-2.0
"""A mock realtime endpoint whose speech onset is known on its own clock, for loopback checks.

It answers silence with a tone and reports when the tone and the user's next voice were audible.
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue
from websockets.asyncio.server import ServerConnection

from benchmarks.duplex.fdx.endpoints import DEFAULT_OUTPUT_RATE_HZ
from benchmarks.duplex.fdx.items import SAMPLE_RATE_HZ

Delivery = Literal["realtime", "burst"]
TONE_HZ = 220
TONE_AMPLITUDE = 8000
DELTA_SECONDS = 0.02
INPUT_VOICE_AMPLITUDE = 64


@dataclass(frozen=True, kw_only=True)
class MockOptions:
    """Mock behavior; burst delivery sends the whole reply at once, so playback drives the trigger."""

    reply_after_ms: float = 300.0
    reply_ms: float = 4000.0
    lead_silence_ms: float = 0.0
    delivery: Delivery = "realtime"
    stop_after_ms: float | None = None
    reject_instructions: bool = False
    conversation_items: bool = False
    max_messages: int = 128
    max_tokens: int = 8192


def sine_tone(
    sample_count: int, frequency_hz: float, sample_rate_hz: int, amplitude: float
) -> NDArray[np.int16]:
    phase = np.arange(sample_count) * 2 * np.pi * frequency_hz / sample_rate_hz
    return (np.sin(phase) * amplitude).astype(np.int16)


class MockSession:
    """The SGLang-Omni native wire subset the realtime client speaks."""

    def __init__(self, websocket: ServerConnection, options: MockOptions) -> None:
        self.websocket = websocket
        self.options = options
        self.output_rate_hz = DEFAULT_OUTPUT_RATE_HZ
        self.input_rate_hz = SAMPLE_RATE_HZ
        self.created_items: list[dict[str, JsonValue]] = []
        self.has_heard_voice = False
        self.silent_since_s: float | None = None
        self.speaker: asyncio.Task[None] | None = None
        self.audible_at_s: float | None = None
        self.user_after_onset_s: float | None = None
        self.is_report_sent = False

    async def emit(self, event_type: str, **fields: JsonValue) -> None:
        event = dict(type=event_type, event_id=f"s{time.perf_counter_ns()}", **fields)
        await self.websocket.send(json.dumps(event))

    async def speak(self) -> None:
        lead_silence_s = self.options.lead_silence_ms / 1000
        pcm = np.concatenate(
            [
                np.zeros(int(self.output_rate_hz * lead_silence_s), np.int16),
                sine_tone(
                    int(self.output_rate_hz * self.options.reply_ms / 1000),
                    TONE_HZ,
                    self.output_rate_hz,
                    TONE_AMPLITUDE,
                ),
            ]
        )
        delta_samples = int(self.output_rate_hz * DELTA_SECONDS)
        started_at_s = time.perf_counter()
        self.audible_at_s = started_at_s + lead_silence_s
        try:
            for i, offset in enumerate(range(0, len(pcm), delta_samples)):
                if self.options.delivery == "realtime":
                    due_s = started_at_s + i * DELTA_SECONDS
                    await asyncio.sleep(max(0, due_s - time.perf_counter()))
                else:
                    pass
                delta = pcm[offset : offset + delta_samples].astype("<i2").tobytes()
                await self.send_audio(base64.b64encode(delta).decode())
            await self.send_done()
        except asyncio.CancelledError:
            await self.send_cancelled()
            raise

    async def stop_speaking(self) -> None:
        if self.speaker is not None:
            self.speaker.cancel()
            await asyncio.gather(self.speaker, return_exceptions=True)
        else:
            pass

    async def send_audio(self, encoded: str) -> None:
        await self.emit(
            "response.output_audio.delta", response_id="r1", item_id="i1", delta=encoded
        )

    async def send_done(self) -> None:
        await self.emit("response.done", response=dict(id="r1", status="completed"))

    async def send_cancelled(self) -> None:
        await self.emit("output_audio_buffer.cleared", response_id="r1")
        await self.emit("response.done", response=dict(id="r1", status="cancelled"))

    async def on_audio(self, pcm: NDArray[np.int16], received_s: float) -> None:
        voiced_indices = np.flatnonzero(np.abs(pcm) > INPUT_VOICE_AMPLITUDE)
        if self.speaker is None and len(voiced_indices):
            self.has_heard_voice, self.silent_since_s = True, None
        elif self.speaker is None and self.has_heard_voice:
            self.silent_since_s = self.silent_since_s or received_s
            if received_s - self.silent_since_s >= self.options.reply_after_ms / 1000:
                self.speaker = asyncio.create_task(self.speak())
            else:
                pass
        elif (
            self.speaker is not None
            and self.user_after_onset_s is None
            and len(voiced_indices)
            and self.audible_at_s is not None
        ):
            # note (Junnan Li): the chunk plays on arrival, its sample k at k / 16 kHz later.
            self.user_after_onset_s = (
                received_s + voiced_indices[0] / self.input_rate_hz
            )
            if self.options.stop_after_ms is not None:
                asyncio.get_running_loop().call_later(
                    self.options.stop_after_ms / 1000, self.speaker.cancel
                )
            else:
                pass
        else:
            pass

    async def report(self) -> None:
        if self.is_report_sent:
            pass
        else:
            self.is_report_sent = True
            await self.emit("mock.report", **self.report_fields())

    def report_fields(self) -> dict[str, JsonValue]:
        return dict(
            audible_at=self.audible_at_s,
            user_after_onset=self.user_after_onset_s,
            heard_delay_s=(
                None
                if self.user_after_onset_s is None or self.audible_at_s is None
                else self.user_after_onset_s - self.audible_at_s
            ),
        )

    async def run(self) -> None:
        await self.emit("session.created", session={})
        async for message in self.websocket:
            received_s = time.perf_counter()
            event = json.loads(message)
            event_type = event.get("type")
            if (
                event_type == "session.update"
                and self.options.reject_instructions
                and event.get("session", {}).get("instructions")
            ):
                await self.emit(
                    "error",
                    error=dict(
                        type="server_error",
                        code="internal",
                        message="VoiceChat currently uses its checkpoint system prompt",
                    ),
                )
            elif event_type == "session.update":
                await self.emit(
                    "session.updated",
                    session=dict(
                        sglang=dict(
                            granted=dict(
                                output_audio_format=dict(rate=DEFAULT_OUTPUT_RATE_HZ)
                            )
                        )
                    ),
                )
            elif event_type == "input_audio_buffer.append":
                pcm = np.frombuffer(base64.b64decode(event["audio"]), dtype="<i2")
                await self.on_audio(pcm, received_s)
            elif (
                event_type == "conversation.item.create"
                and not self.options.conversation_items
            ):
                await self.emit(
                    "error",
                    error=dict(
                        type="invalid_request_error",
                        code="not_supported",
                        message="conversation.item.create is not supported",
                    ),
                )
            elif event_type == "conversation.item.create":
                created = dict(event["item"], id=f"item_{len(self.created_items)}")
                self.created_items.append(created)
                await self.emit("conversation.item.created", item=created)
            elif event_type == "sglang.input_audio.end":
                await self.emit("sglang.input_audio.drained")
            elif event_type == "session.close":
                await self.stop_speaking()
                await self.report()
                await self.emit("session.closed")
                return
            else:
                pass
