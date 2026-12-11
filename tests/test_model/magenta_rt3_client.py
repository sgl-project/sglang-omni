# SPDX-License-Identifier: Apache-2.0
"""A Magenta RealTime 3 /v1/realtime client: streams 48 kHz mono or interleaved stereo PCM16 one 40 ms frame at a time and collects the accompaniment."""

from __future__ import annotations

import asyncio
import base64
import json
import time
from dataclasses import dataclass, field

import numpy as np
from websockets.asyncio.client import ClientConnection, connect

SAMPLE_RATE_HZ = 48_000
FRAME_SAMPLES = 1920
FRAME_SECONDS = FRAME_SAMPLES / SAMPLE_RATE_HZ
PCM16_BYTES_PER_SAMPLE = 2
# Note (Junnan Li): Room for session setup, the last units and the close handshake.
SESSION_TIMEOUT_MARGIN_S = 60.0


@dataclass(kw_only=True)
class SessionResult:
    audio: bytes
    round_trip_s: list[float]
    late_frames: int
    events: list[dict[str, object]] = field(repr=False)


def synthesize_loop(seconds: float, *, tempo_bpm: float = 120.0) -> np.ndarray:
    """A drum and bass loop as float32 mono at 48 kHz: kick, snare, hi-hat and a two-bar bass line."""
    sample_count = int(seconds * SAMPLE_RATE_HZ)
    time_s = np.arange(sample_count) / SAMPLE_RATE_HZ
    beat_s = 60.0 / tempo_bpm
    beat_phase = (time_s % beat_s) / beat_s
    beat_index = (time_s // beat_s).astype(np.int64)
    since_beat_s = beat_phase * beat_s
    kick = np.sin(2 * np.pi * (50 + 100 * np.exp(-since_beat_s * 30)) * since_beat_s)
    kick *= np.exp(-since_beat_s * 8) * (beat_index % 2 == 0)
    rng = np.random.default_rng(0)
    noise = rng.standard_normal(sample_count)
    snare = noise * np.exp(-since_beat_s * 20) * (beat_index % 2 == 1) * 0.5
    eighth_s = beat_s / 2
    since_eighth_s = time_s % eighth_s
    hihat = np.diff(noise, prepend=0.0) * np.exp(-since_eighth_s * 80) * 0.15
    bass_notes_hz = np.array([55.0, 55.0, 65.4, 73.4, 55.0, 49.0, 65.4, 61.7])
    bass_hz = bass_notes_hz[beat_index % len(bass_notes_hz)]
    bass = (
        np.sign(np.sin(2 * np.pi * bass_hz * time_s)) * np.exp(-since_beat_s * 3) * 0.25
    )
    mix = 0.6 * kick + 0.3 * snare + hihat + bass
    return (0.7 * mix / np.abs(mix).max()).astype(np.float32)


def to_pcm16(samples: np.ndarray) -> bytes:
    """Float samples, [samples] or [samples, channels], as interleaved PCM16."""
    return (np.clip(samples, -1.0, 1.0) * 32767).round().astype("<i2").tobytes()


async def receive_until(
    websocket: ClientConnection, final_type: str, events: list[dict[str, object]]
) -> dict[str, object]:
    while True:
        event = json.loads(await websocket.recv())
        events.append(event)
        if event["type"] == final_type:
            return event
        elif event["type"] in ("error", "session.closed"):
            raise RuntimeError(f"session failed: {event}")
        else:
            pass


async def stream_session(
    url: str,
    pcm: bytes,
    *,
    channels: int = 1,
    sampling: dict[str, object] | None = None,
    instructions: str | None = None,
    updates: dict[int, dict[str, object]] | None = None,
    paced: bool = True,
) -> SessionResult:
    """Send pcm in 40 ms frames, paced to the audio clock unless paced is False.

    channels is the input and output channel count; a mono session leaves the
    field out of its audio formats, as a client from before stereo did.
    instructions is the text style prompt. updates maps a frame index to a
    session patch sent before that frame; the client waits for session.updated,
    so the patch applies from that frame on.
    """
    updates = updates or {}
    frame_bytes = FRAME_SAMPLES * PCM16_BYTES_PER_SAMPLE * channels
    assert len(pcm) % frame_bytes == 0
    frame_count = len(pcm) // frame_bytes
    events: list[dict[str, object]] = []
    sent_at: list[float] = []
    received_at: list[float] = []
    audio: list[bytes] = []
    audio_format: dict[str, object] = {"type": "audio/pcm", "rate": SAMPLE_RATE_HZ}
    if channels != 1:
        audio_format["channels"] = channels
    else:
        pass
    timeout_s = frame_count * FRAME_SECONDS + SESSION_TIMEOUT_MARGIN_S
    async with (
        asyncio.timeout(timeout_s),
        connect(url, proxy=None, max_size=None) as websocket,
    ):
        await receive_until(websocket, "session.created", events)
        await websocket.send(
            json.dumps(
                {
                    "type": "session.update",
                    "event_id": "open",
                    "session": {
                        "type": "realtime",
                        "output_modalities": ["audio"],
                        "audio": {
                            "input": {"format": audio_format},
                            **(
                                {}
                                if channels == 1
                                else {"output": {"format": audio_format}}
                            ),
                        },
                        "sglang": {"sampling": sampling or {}},
                        **(
                            {}
                            if instructions is None
                            else {"instructions": instructions}
                        ),
                    },
                }
            )
        )
        await receive_until(websocket, "session.updated", events)
        updated = asyncio.Event()
        finished = asyncio.Event()

        async def read_events() -> None:
            while not finished.is_set():
                event = json.loads(await websocket.recv())
                events.append(event)
                kind = event["type"]
                if kind == "response.output_audio.delta":
                    audio.append(base64.b64decode(event["delta"]))
                elif kind == "sglang.unit.done":
                    # Note (Junnan Li): The first unit only primes the encoder and carries no audio, so a unit's completion, not its audio, times its round trip.
                    received_at.append(time.perf_counter())
                elif kind == "session.updated":
                    updated.set()
                elif kind == "sglang.input_audio.drained":
                    finished.set()
                elif kind in ("error", "session.closed"):
                    raise RuntimeError(f"session failed: {event}")
                else:
                    pass

        reader = asyncio.create_task(read_events())
        start_s = time.perf_counter()
        for frame in range(frame_count):
            if frame in updates:
                updated.clear()
                await websocket.send(
                    json.dumps(
                        {
                            "type": "session.update",
                            "event_id": f"update-{frame}",
                            "session": updates[frame],
                        }
                    )
                )
                await updated.wait()
            else:
                pass
            if paced:
                await asyncio.sleep(
                    max(0.0, start_s + frame * FRAME_SECONDS - time.perf_counter())
                )
            else:
                pass
            sent_at.append(time.perf_counter())
            await websocket.send(
                json.dumps(
                    {
                        "type": "input_audio_buffer.append",
                        "event_id": f"audio-{frame}",
                        "sglang": {"seq": frame},
                        "audio": base64.b64encode(
                            pcm[frame * frame_bytes : (frame + 1) * frame_bytes]
                        ).decode(),
                    }
                )
            )
        await websocket.send(
            json.dumps({"type": "sglang.input_audio.end", "event_id": "end"})
        )
        await reader
        await websocket.send(json.dumps({"type": "session.close", "event_id": "close"}))
        await receive_until(websocket, "session.closed", events)
    round_trip_s = [received - sent for sent, received in zip(sent_at, received_at)]
    return SessionResult(
        audio=b"".join(audio),
        round_trip_s=round_trip_s,
        late_frames=sum(delay > FRAME_SECONDS for delay in round_trip_s),
        events=events,
    )
