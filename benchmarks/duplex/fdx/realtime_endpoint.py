# SPDX-License-Identifier: Apache-2.0
"""Client for the /v1/realtime family: SGLang-Omni native and turn-based, OpenAI Realtime."""

from __future__ import annotations

import asyncio
import base64
import json
import os
from dataclasses import dataclass
from typing import Literal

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

RealtimeProtocol = Literal["sglang-native", "sglang-turn", "openai"]
DEFAULT_TURN_DETECTION: dict[str, JsonValue] = {"type": "server_vad"}
AUDIO_DELTAS = ("response.output_audio.delta", "response.audio.delta")
TEXT_DELTAS = (
    "response.output_text.delta",
    "response.output_audio_transcript.delta",
    "response.text.delta",
    "response.audio_transcript.delta",
)


@dataclass(frozen=True, kw_only=True)
class Profile:
    protocol: RealtimeProtocol
    output_rate_hz: int
    input_rate_hz: int = SAMPLE_RATE_HZ


PROFILES: dict[str, Profile] = {
    "minicpmo": Profile(protocol="sglang-native", output_rate_hz=24000),
    "nemotron-voicechat": Profile(protocol="sglang-native", output_rate_hz=22050),
    "personaplex": Profile(
        protocol="sglang-native", output_rate_hz=24000, input_rate_hz=24000
    ),
    "sglang-native": Profile(protocol="sglang-native", output_rate_hz=24000),
    "turn-based": Profile(protocol="sglang-turn", output_rate_hz=24000),
    "cascade": Profile(protocol="sglang-turn", output_rate_hz=24000),
    "openai": Profile(protocol="openai", output_rate_hz=24000, input_rate_hz=24000),
}


class RealtimeEndpoint(EndpointAdapter):
    def __init__(
        self,
        *,
        endpoint_url: str,
        profile_name: str,
        timeout_s: float,
        model: str | None,
        truncate_heard: bool,
        turn_detection: dict[str, JsonValue] | None,
    ) -> None:
        super().__init__(endpoint_url=endpoint_url, timeout_s=timeout_s)
        self.profile_name = profile_name
        self.profile = PROFILES[profile_name]
        self.output_rate_hz = self.profile.output_rate_hz
        self.input_rate_hz = self.profile.input_rate_hz
        self.model = model
        self.truncate_heard = truncate_heard
        self.turn_detection = turn_detection or dict(DEFAULT_TURN_DETECTION)
        self.input_chunk_index = 0
        self.response_id = ""
        self.response_item_ids: dict[str, str] = {}
        self.granted: dict[str, JsonValue] = {}

    async def receive(self) -> None:
        try:
            async for message in self.websocket:
                event = json.loads(message)
                event_type = event.get("type", "")
                self.latest_events[event_type] = event
                self.record_received(event)
                if event_type == "error":
                    raise RuntimeError(f"endpoint error: {event.get('error')}")
                else:
                    self.events_seen.setdefault(event_type, asyncio.Event()).set()
                    await self.handle(event_type, event)
                if event_type == "session.closed":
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

    async def handle(self, event_type: str, event: dict[str, JsonValue]) -> None:
        response_id = event.get("response_id", "") or self.response_id
        if event_type in AUDIO_DELTAS:
            self.response_id = response_id
            if event.get("item_id"):
                self.response_item_ids[response_id] = event["item_id"]
            else:
                pass
            await self.outputs_queue.put(
                OutputEvent(
                    kind="audio",
                    audio=base64.b64decode(event["delta"]),
                    sample_rate_hz=self.output_rate_hz,
                    response_id=response_id,
                    item_id=event.get("item_id", ""),
                )
            )
        elif event_type in TEXT_DELTAS:
            await self.outputs_queue.put(
                OutputEvent(
                    kind="text", text=event.get("delta", ""), response_id=response_id
                )
            )
        elif event_type == "output_audio_buffer.cleared" or (
            event_type == "input_audio_buffer.speech_started"
            and self.profile.protocol != "sglang-native"
        ):
            # note (Junnan Li): turn-based endpoints barge in on user speech; playback stops.
            if self.response_id:
                await self.outputs_queue.put(
                    OutputEvent(
                        kind="cancel",
                        response_id=self.response_id,
                        item_id=self.response_item_ids.get(self.response_id, ""),
                    )
                )
            else:
                pass
        elif event_type == "response.done":
            response = event.get("response", {})
            status = response.get("status")
            reason = (response.get("status_details") or {}).get("reason")
            if status == "failed" or (
                status == "incomplete" and reason != "max_output_tokens"
            ):
                raise RuntimeError(f"response failed: {response}")
            else:
                await self.outputs_queue.put(
                    OutputEvent(
                        kind="cancel" if status == "cancelled" else "end",
                        response_id=response.get("id", response_id),
                    )
                )
        elif event_type == "mock.report":
            self.endpoint_report = {
                name: value
                for name, value in event.items()
                if name not in REPORT_SKIPPED_FIELDS
            }
        else:
            pass

    async def open(
        self,
        *,
        instructions: str | None,
        history: list[HistoryTurn],
        history_mode: HistoryMode,
    ) -> None:
        if history and history_mode == "none":
            raise UnsupportedError("item has history but history_mode is none")
        elif history_mode == "instructions":
            instructions = history_as_instructions(instructions, history)
        else:
            pass
        headers = None
        if self.profile.protocol == "openai":
            api_key = os.environ.get(OPENAI_API_KEY_ENV)
            if not api_key:
                raise RuntimeError(f"{OPENAI_API_KEY_ENV} is not set")
            else:
                headers = {"Authorization": f"Bearer {api_key}"}
        else:
            pass
        self.websocket = await connect(
            self.endpoint_url,
            max_size=MAX_MESSAGE_BYTES,
            compression=None,
            ping_interval=None,
            open_timeout=self.timeout_s,
            additional_headers=headers,
        )
        self.receiver = asyncio.create_task(self.receive())
        if self.profile.protocol != "openai":
            await self.wait_for_event("session.created")
        else:
            pass
        if self.profile.protocol == "sglang-native":
            session_config: dict[str, JsonValue] = dict(output_modalities=["audio"])
        elif self.profile.protocol == "sglang-turn":
            session_config = dict(
                output_modalities=["audio"],
                audio={"input": {"turn_detection": self.turn_detection}},
            )
        else:
            session_config = dict(
                type="realtime",
                output_modalities=["audio"],
                audio={
                    "input": {
                        "format": {"type": "audio/pcm", "rate": self.input_rate_hz},
                        "turn_detection": self.turn_detection,
                    },
                    "output": {
                        "format": {"type": "audio/pcm", "rate": self.output_rate_hz}
                    },
                },
            )
            if self.model:
                session_config["model"] = self.model
            else:
                pass
        if instructions:
            session_config["instructions"] = instructions
        else:
            pass
        await self.send_event("session.update", session=session_config)
        try:
            updated = await self.wait_for_event("session.updated")
        except RuntimeError as exc:
            # note (Junnan Li): refusing the update refuses its instructions, whatever the code.
            if instructions:
                raise UnsupportedError(
                    f"{self.profile_name}: endpoint rejected instructions: {exc}"
                ) from exc
            else:
                raise
        session = updated.get("session", {})
        self.granted = (session.get("sglang") or {}).get("granted", {})
        audio = session.get("audio", {})
        self.input_rate_hz = (self.granted.get("input_audio_format") or {}).get(
            "rate",
            audio.get("input", {}).get("format", {}).get("rate", self.input_rate_hz),
        )
        self.output_rate_hz = (self.granted.get("output_audio_format") or {}).get(
            "rate",
            audio.get("output", {}).get("format", {}).get("rate", self.output_rate_hz),
        )
        if history and history_mode == "native":
            # note (Junnan Li): ask the endpoint itself; each turn must come back as created.
            for turn in history:
                content_type = "input_text" if turn["role"] == "user" else "output_text"
                self.events_seen.setdefault(
                    "conversation.item.created", asyncio.Event()
                ).clear()
                await self.send_event(
                    "conversation.item.create",
                    item=dict(
                        type="message",
                        role=turn["role"],
                        content=[{"type": content_type, "text": turn["text"]}],
                    ),
                )
                try:
                    await self.wait_for_event("conversation.item.created")
                except RuntimeError as exc:
                    raise UnsupportedError(
                        f"{self.profile_name}: conversation.item.create refused: {exc}"
                    ) from exc
        else:
            pass

    async def send_audio(self, chunk: bytes, stream_offset_s: float) -> None:
        if self.failure is not None:
            raise self.failure
        else:
            pass
        pcm = resample_pcm(chunk, SAMPLE_RATE_HZ, self.input_rate_hz)
        fields: dict[str, JsonValue] = dict(audio=base64.b64encode(pcm).decode("ascii"))
        if self.profile.protocol != "openai":
            fields["sglang"] = {
                "seq": self.input_chunk_index,
                "t_start_ms": stream_offset_s * 1000,
            }
        else:
            pass
        await self.send_event("input_audio_buffer.append", **fields)
        self.input_chunk_index += 1

    async def report_heard(
        self, response_id: str, item_id: str, item_heard_ms: float
    ) -> None:
        truncated_item_id = item_id or self.response_item_ids.get(response_id, "")
        if (
            self.truncate_heard
            and truncated_item_id
            and self.profile.protocol != "sglang-native"
        ):
            await self.send_event(
                "conversation.item.truncate",
                item_id=truncated_item_id,
                content_index=0,
                audio_end_ms=max(0, int(item_heard_ms)),
            )
        else:
            pass

    async def finish(self) -> None:
        if self.profile.protocol == "openai":
            pass
        else:
            await self.send_event("sglang.input_audio.end")
            await self.wait_for_event("sglang.input_audio.drained")

    async def close(self) -> None:
        if self.is_closed:
            pass
        else:
            self.is_closed = True
            try:
                if (
                    self.websocket is not None
                    and self.failure is None
                    and self.profile.protocol != "openai"
                ):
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
                profile=self.profile_name,
                protocol=self.profile.protocol,
                input_rate=self.input_rate_hz,
                output_rate=self.output_rate_hz,
                granted=self.granted,
                truncate_heard=self.truncate_heard,
                turn_detection=self.turn_detection,
            )
        )
