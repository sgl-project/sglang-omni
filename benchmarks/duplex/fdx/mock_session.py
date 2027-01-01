# SPDX-License-Identifier: Apache-2.0
"""A mock realtime endpoint whose speech onset is known on its own clock: it answers silence with a tone and reports when the tone and the user's next voice were audible."""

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
from websockets.asyncio.server import Server, ServerConnection, serve

from benchmarks.duplex.fdx.items import SAMPLE_RATE_HZ
from benchmarks.duplex.fdx.realtime_endpoint import MAX_MESSAGE_BYTES

Delivery = Literal["realtime", "burst"]
MOCK_HOST = "127.0.0.1"
MOCK_PATH = "/v1/realtime"
OUTPUT_RATE_HZ = 24000
TONE_HZ = 220
TONE_AMPLITUDE = 8000
DELTA_SECONDS = 0.02
INPUT_VOICE_AMPLITUDE = 64


@dataclass(frozen=True, kw_only=True)
class MockOptions:
    """Burst delivery sends the whole reply at once; stop_after_ms cancels the reply that long after the user's next voice."""

    reply_after_ms: float = 300.0
    reply_ms: float = 4000.0
    lead_silence_ms: float = 0.0
    delivery: Delivery = "realtime"
    stop_after_ms: float | None = None
    cascade_capabilities: bool = False
    downgrade_tentative: bool = False
    controlled_scenario: bool = False


def sine_tone(
    sample_count: int, frequency_hz: float, sample_rate_hz: int, amplitude: float
) -> NDArray[np.int16]:
    phase = np.arange(sample_count) * 2 * np.pi * frequency_hz / sample_rate_hz
    return (np.sin(phase) * amplitude).astype(np.int16)


class MockSession:
    """One session: a single reply after the first user turn."""

    def __init__(self, websocket: ServerConnection, options: MockOptions) -> None:
        self.websocket = websocket
        self.options = options
        self.has_heard_voice = False
        self.silent_since_s: float | None = None
        self.speaker: asyncio.Task[None] | None = None
        self.audible_at_s: float | None = None
        self.user_after_onset_s: float | None = None

    async def emit(self, event_type: str, **fields: JsonValue) -> None:
        event = dict(type=event_type, event_id=f"s{time.perf_counter_ns()}", **fields)
        await self.websocket.send(json.dumps(event))

    async def speak(self) -> None:
        if self.options.cascade_capabilities:
            await self.emit("response.created", response=dict(id="r1"))
        if self.options.controlled_scenario:
            pcm = sine_tone(
                OUTPUT_RATE_HZ // 10, TONE_HZ, OUTPUT_RATE_HZ, TONE_AMPLITUDE
            )
            delta = base64.b64encode(pcm.astype("<i2").tobytes()).decode()
            await self.emit(
                "response.output_audio.delta",
                response_id="r1",
                item_id="i1",
                delta=delta,
            )
            await asyncio.sleep(DELTA_SECONDS)
            await self.emit("sglang.output.pause", response_id="r1")
            await self.emit(
                "response.output_audio.delta",
                response_id="r1",
                item_id="i1",
                delta=delta,
            )
            await self.emit("sglang.output.resume", response_id="r1")
            await asyncio.sleep(DELTA_SECONDS)
            await self.emit("sglang.output.stop", response_id="r1")
            await self.emit(
                "response.done",
                response=dict(
                    id="r1",
                    status="cancelled",
                    status_details=dict(reason="interrupted"),
                ),
            )
            return
        lead_silence_s = self.options.lead_silence_ms / 1000
        pcm = np.concatenate(
            [
                np.zeros(int(OUTPUT_RATE_HZ * lead_silence_s), np.int16),
                sine_tone(
                    int(OUTPUT_RATE_HZ * self.options.reply_ms / 1000),
                    TONE_HZ,
                    OUTPUT_RATE_HZ,
                    TONE_AMPLITUDE,
                ),
            ]
        )
        delta_samples = int(OUTPUT_RATE_HZ * DELTA_SECONDS)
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
                await self.emit(
                    "response.output_audio.delta",
                    response_id="r1",
                    item_id="i1",
                    delta=base64.b64encode(delta).decode(),
                )
            await self.emit("response.done", response=dict(id="r1", status="completed"))
        except asyncio.CancelledError:
            await self.emit("output_audio_buffer.cleared", response_id="r1")
            await self.emit("response.done", response=dict(id="r1", status="cancelled"))
            raise

    def on_audio(self, pcm: NDArray[np.int16], received_s: float) -> None:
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
            self.audible_at_s is not None
            and self.user_after_onset_s is None
            and len(voiced_indices)
        ):
            # note (Junnan Li): the chunk plays on arrival, its sample k at k / 16 kHz later.
            self.user_after_onset_s = received_s + voiced_indices[0] / SAMPLE_RATE_HZ
            if self.options.stop_after_ms is not None:
                asyncio.get_running_loop().call_later(
                    self.options.stop_after_ms / 1000, self.speaker.cancel
                )
            else:
                pass
        else:
            pass

    async def close(self) -> None:
        if self.speaker is not None:
            self.speaker.cancel()
            await asyncio.gather(self.speaker, return_exceptions=True)
        else:
            pass
        heard_delay_s = (
            None
            if self.user_after_onset_s is None
            else self.user_after_onset_s - self.audible_at_s
        )
        await self.emit("mock.report", heard_delay_s=heard_delay_s)
        await self.emit("session.closed")

    async def run(self) -> None:
        support = (
            dict(
                supports_priority_output_control=True,
                supports_tentative_barge_in=True,
            )
            if self.options.cascade_capabilities
            else {}
        )
        await self.emit("session.created", session=dict(sglang=support))
        async for message in self.websocket:
            received_s = time.perf_counter()
            event = json.loads(message)
            event_type = event["type"]
            if event_type == "session.update":
                output_format = dict(rate=OUTPUT_RATE_HZ)
                requested = event["session"].get("sglang", {})
                extension = (
                    support
                    | requested
                    | dict(
                        granted=support
                        | dict(
                            output_audio_format=output_format,
                            tentative_barge_in=requested.get(
                                "tentative_barge_in", False
                            )
                            and not self.options.downgrade_tentative,
                        )
                    )
                    if self.options.cascade_capabilities
                    else dict(granted=dict(output_audio_format=output_format))
                )
                await self.emit(
                    "session.updated",
                    session=dict(sglang=extension, model="mock-cascade"),
                )
            elif event_type == "input_audio_buffer.append":
                pcm = np.frombuffer(base64.b64decode(event["audio"]), dtype="<i2")
                self.on_audio(pcm, received_s)
            elif event_type == "sglang.input_audio.end":
                await self.emit("sglang.input_audio.drained")
            elif event_type == "session.close":
                await self.close()
                return
            else:
                pass


async def start_mock_server(options: MockOptions) -> tuple[Server, str]:
    """Start a mock server on a free loopback port; returns it and its URL."""

    async def handle_connection(websocket: ServerConnection) -> None:
        await MockSession(websocket, options).run()

    server = await serve(
        handle_connection, MOCK_HOST, 0, compression=None, max_size=MAX_MESSAGE_BYTES
    )
    port = server.sockets[0].getsockname()[1]
    return server, f"ws://{MOCK_HOST}:{port}{MOCK_PATH}"
