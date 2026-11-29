# SPDX-License-Identifier: Apache-2.0
"""Client for the OpenAI Live API (gpt-live-1), with history written in session.start."""

from __future__ import annotations

import asyncio
import base64
import json
import os

from pydantic import JsonValue
from websockets.asyncio.client import connect

from benchmarks.duplex.fdx.endpoints import (
    MAX_MESSAGE_BYTES,
    OPENAI_API_KEY_ENV,
    REPORT_SKIPPED_FIELDS,
    EndpointAdapter,
    HistoryMode,
    OutputEvent,
    UnsupportedError,
    history_as_instructions,
)
from benchmarks.duplex.fdx.items import SAMPLE_RATE_HZ, HistoryTurn
from benchmarks.duplex.fdx.playback import resample_pcm

OPENAI_LIVE_URL = "wss://api.openai.com/v1/live/sessions"
OPENAI_LIVE_MODEL = "gpt-live-1"
# note (Junnan Li): one format serves both directions; 16 kHz leaves the input unresampled.
OPENAI_LIVE_RATE_HZ = 16000
# note (Junnan Li): the server enforces the 8,192 rendered-token cap itself.
MAX_HISTORY_MESSAGES = 128


class OpenAILiveError(RuntimeError):
    """An error event from the Live API, with the fields that say what it refers to."""

    def __init__(self, error: dict[str, JsonValue]) -> None:
        super().__init__(f"endpoint error: {error}")
        self.client_event_id = error.get("client_event_id")
        self.parameter = error.get("param") or ""
        self.detail = error.get("message") or ""


class OpenAILive(EndpointAdapter):
    """Full-duplex gpt-live-1: no response, interruption or turn events and no truncate."""

    def __init__(
        self, *, endpoint_url: str, model: str, voice: str | None, timeout_s: float
    ) -> None:
        super().__init__(endpoint_url=endpoint_url, timeout_s=timeout_s)
        self.model = model
        self.voice = voice
        self.sample_rate_hz = OPENAI_LIVE_RATE_HZ
        self.session: dict[str, JsonValue] = {}

    async def receive(self) -> None:
        try:
            async for message in self.websocket:
                event = json.loads(message)
                event_type = event.get("type", "")
                self.latest_events[event_type] = event
                self.record_received(event)
                if event_type == "error":
                    raise OpenAILiveError(event.get("error") or {})
                else:
                    self.events_seen.setdefault(event_type, asyncio.Event()).set()
                if event_type == "session.output_audio.delta":
                    await self.outputs_queue.put(
                        OutputEvent(
                            kind="audio",
                            audio=base64.b64decode(event["delta"]),
                            sample_rate_hz=self.sample_rate_hz,
                        )
                    )
                elif event_type == "session.output_transcript.delta":
                    await self.outputs_queue.put(
                        OutputEvent(
                            kind="text",
                            text=event.get("delta", ""),
                            trace_fields=dict(
                                start_ms=event.get("start_ms"),
                                end_ms=event.get("end_ms"),
                            ),
                        )
                    )
                elif event_type == "mock.report":
                    self.endpoint_report = {
                        name: value
                        for name, value in event.items()
                        if name not in REPORT_SKIPPED_FIELDS
                    }
                elif event_type == "session.closed":
                    return
                else:
                    pass
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # note (Junnan Li): surfaced through outputs() and wait_for_event().
            self.failure = exc
            self.failed.set()
        finally:
            await self.outputs_queue.put(None)

    async def open(
        self,
        *,
        instructions: str | None,
        history: list[HistoryTurn],
        history_mode: HistoryMode,
    ) -> None:
        is_native = history_mode == "native" and bool(history)
        if history and history_mode == "none":
            raise UnsupportedError("item has history but history_mode is none")
        elif is_native and len(history) > MAX_HISTORY_MESSAGES:
            raise UnsupportedError(
                f"gpt-live-1 takes at most {MAX_HISTORY_MESSAGES} history messages, "
                f"item has {len(history)}"
            )
        elif history_mode == "instructions":
            instructions = history_as_instructions(instructions, history)
        else:
            pass
        api_key = os.environ.get(OPENAI_API_KEY_ENV)
        if not api_key:
            raise RuntimeError(f"{OPENAI_API_KEY_ENV} is not set")
        else:
            pass
        self.websocket = await connect(
            self.endpoint_url,
            max_size=MAX_MESSAGE_BYTES,
            compression=None,
            ping_interval=None,
            open_timeout=self.timeout_s,
            additional_headers={"Authorization": f"Bearer {api_key}"},
        )
        self.receiver = asyncio.create_task(self.receive())
        # note (Junnan Li): the API reference puts one format for both directions here.
        audio: dict[str, JsonValue] = {
            "format": {"type": "audio/pcm", "rate": self.sample_rate_hz}
        }
        if self.voice:
            audio["output"] = {"voice": self.voice}
        else:
            pass
        session: dict[str, JsonValue] = dict(model=self.model, audio=audio)
        if instructions:
            session["instructions"] = instructions
        else:
            pass
        if is_native:
            session["input"] = [
                dict(
                    type="message",
                    role=turn["role"],
                    content=[
                        {
                            "type": (
                                "input_text"
                                if turn["role"] == "user"
                                else "output_text"
                            ),
                            "text": turn["text"],
                        }
                    ],
                )
                for turn in history
            ]
        else:
            pass
        start_event_id = await self.send_event("session.start", session=session)
        try:
            started = await self.wait_for_event("session.started")
        except OpenAILiveError as exc:
            if (
                is_native
                and exc.client_event_id == start_event_id
                and "input" in f"{exc.parameter} {exc.detail}"
            ):
                raise UnsupportedError(f"gpt-live-1 rejected history: {exc}") from exc
            else:
                raise
        self.session = started.get("session", {})
        self.sample_rate_hz = (self.session.get("audio", {}).get("format") or {}).get(
            "rate", self.sample_rate_hz
        )

    async def send_audio(self, chunk: bytes, stream_offset_s: float) -> None:
        if self.failure is not None:
            raise self.failure
        else:
            pass
        pcm = resample_pcm(chunk, SAMPLE_RATE_HZ, self.sample_rate_hz)
        await self.send_event(
            "session.input_audio.append", audio=base64.b64encode(pcm).decode("ascii")
        )

    async def close(self) -> None:
        if self.is_closed:
            pass
        else:
            self.is_closed = True
            try:
                if self.websocket is not None and self.failure is None:
                    await self.send_event("session.close")
                    await self.wait_for_event("session.closed")
                else:
                    pass
            finally:
                await self.close_transport()

    def describe(self) -> dict[str, JsonValue]:
        return self.with_report(
            dict(
                endpoint=self.endpoint_url,
                system="openai-live",
                model=self.model,
                input_rate=self.sample_rate_hz,
                output_rate=self.sample_rate_hz,
                session_id=self.session.get("id"),
                heard="none (no truncate in the Live API)",
            )
        )
