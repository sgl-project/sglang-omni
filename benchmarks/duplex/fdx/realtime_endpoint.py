# SPDX-License-Identifier: Apache-2.0
"""Client for one /v1/realtime session, native full-duplex or turn-based."""

from __future__ import annotations

import asyncio
import base64
import json
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import Literal, Protocol

from pydantic import JsonValue
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import InvalidStatus

from benchmarks.duplex.fdx.items import SAMPLE_RATE_HZ
from benchmarks.duplex.fdx.playback import resample_pcm
from benchmarks.duplex.fdx.trace import WireDirection

RealtimeProtocol = Literal["native", "turn_based"]
ProfileName = Literal[
    "minicpmo", "nemotron-voicechat", "personaplex", "turn-based", "cascade"
]
CascadePlayback = Literal["legacy", "priority", "tentative"]
OutputKind = Literal[
    "audio", "text", "cancel", "end", "created", "pause", "resume", "stop"
]
MAX_MESSAGE_BYTES = 16 * 1024 * 1024
HANDSHAKE_RETRY_INTERVAL_S = 0.25
REPORT_SKIPPED_FIELDS = ("type", "event_id")
# note (luojiaxuan): input_end closes the reply a model is still giving when the client ends its audio, after everything the session records.
CUT_SHORT_REASONS = ("max_output_tokens", "input_end")
TEXT_DELTAS = ("response.output_text.delta", "response.output_audio_transcript.delta")


@dataclass(frozen=True, kw_only=True)
class Profile:
    """The audio rates are the ones to assume until session.updated grants others."""

    protocol: RealtimeProtocol
    output_rate_hz: int
    input_rate_hz: int = SAMPLE_RATE_HZ


PROFILES: dict[ProfileName, Profile] = {
    "minicpmo": Profile(protocol="native", output_rate_hz=24000),
    "nemotron-voicechat": Profile(protocol="native", output_rate_hz=22050),
    "personaplex": Profile(
        protocol="native", output_rate_hz=24000, input_rate_hz=24000
    ),
    "turn-based": Profile(protocol="turn_based", output_rate_hz=24000),
    "cascade": Profile(protocol="turn_based", output_rate_hz=24000),
}


class WireRecorder(Protocol):
    def __call__(self, direction: WireDirection, message: dict[str, JsonValue]) -> None:
        """Record one message of the session."""


@dataclass(kw_only=True)
class OutputEvent:
    kind: OutputKind
    audio: bytes = b""
    text: str = ""
    sample_rate_hz: int = 0
    response_id: str = ""
    item_id: str = ""
    content_index: int = 0
    terminal_status: str = ""
    terminal_reason: str = ""


class ResponseFailure(RuntimeError):
    """A failed response terminal reported by the endpoint."""

    def __init__(self, response_id: str, status: str, reason: str | None) -> None:
        self.response_id = response_id
        self.status = status
        self.reason = reason
        super().__init__(
            f"response {response_id} failed: status={status}, reason={reason}"
        )


@dataclass(frozen=True, kw_only=True)
class EndpointSettings:
    endpoint_url: str
    profile_name: ProfileName
    timeout_s: float
    cascade_playback: CascadePlayback | None = None
    expected_model: str | None = None
    turn_detection: dict[str, JsonValue] = field(
        default_factory=lambda: {"type": "server_vad"}
    )


class RealtimeEndpoint:
    """PCM is little-endian int16; send_audio takes 16 kHz and resamples to the granted rate."""

    def __init__(self, endpoint_settings: EndpointSettings) -> None:
        self.endpoint_settings = endpoint_settings
        self.timeout_s = endpoint_settings.timeout_s
        self.profile = PROFILES[endpoint_settings.profile_name]
        self.output_rate_hz = self.profile.output_rate_hz
        self.input_rate_hz = self.profile.input_rate_hz
        self.wire_recorder: WireRecorder | None = None
        self.outputs_queue: asyncio.Queue[OutputEvent | None] = asyncio.Queue()
        self.failure: Exception | None = None
        self.failed = asyncio.Event()
        self.websocket: ClientConnection | None = None
        self.receiver: asyncio.Task[None] | None = None
        self.is_closed = False
        self.events_seen: dict[str, asyncio.Event] = {}
        self.latest_events: dict[str, dict[str, JsonValue]] = {}
        self.input_chunk_index = 0
        self.response_id = ""
        self.response_item_ids: dict[str, str] = {}
        self.granted: dict[str, JsonValue] = {}
        self.handshake_retries = 0
        self.endpoint_report: dict[str, JsonValue] | None = None
        self.requested: dict[str, JsonValue] = {}
        self.effective: dict[str, JsonValue] = {}
        self.model: str | None = None
        self.negotiated = False

    @property
    def controlled_playback(self) -> bool:
        return self.endpoint_settings.cascade_playback in ("priority", "tentative")

    def record_wire(
        self, direction: WireDirection, message: dict[str, JsonValue]
    ) -> None:
        if self.wire_recorder is not None:
            self.wire_recorder(direction, message)
        else:
            pass

    async def send_event(self, event_type: str, **fields: JsonValue) -> None:
        event = dict(type=event_type, event_id=uuid.uuid4().hex, **fields)
        self.record_wire("send", event)
        await self.websocket.send(json.dumps(event))

    async def wait_for_event(self, event_type: str) -> dict[str, JsonValue]:
        """The latest event of this type once one arrived; a receive failure is raised."""
        has_arrived = self.events_seen.setdefault(event_type, asyncio.Event())
        waiters = [
            asyncio.ensure_future(has_arrived.wait()),
            asyncio.ensure_future(self.failed.wait()),
        ]
        try:
            await asyncio.wait(
                waiters, timeout=self.timeout_s, return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            for waiter in waiters:
                waiter.cancel()
        if self.failure is not None:
            raise self.failure
        elif not has_arrived.is_set():
            raise TimeoutError(f"no {event_type} within {self.timeout_s}s")
        else:
            return self.latest_events[event_type]

    async def outputs(self) -> AsyncIterator[OutputEvent]:
        while (output_event := await self.outputs_queue.get()) is not None:
            yield output_event
        if self.failure is not None:
            raise self.failure
        else:
            pass

    async def receive(self) -> None:
        try:
            async for message in self.websocket:
                event = json.loads(message)
                event_type = event.get("type", "")
                self.latest_events[event_type] = event
                self.record_wire("recv", event)
                if event_type == "error":
                    raise RuntimeError(f"endpoint error: {event.get('error')}")
                else:
                    self.events_seen.setdefault(event_type, asyncio.Event()).set()
                    self.handle(event_type, event)
                if event_type == "session.closed":
                    return
                else:
                    pass
        except Exception as exc:
            # note (luojiaxuan): surfaced through outputs() and wait_for_event().
            self.failure = exc
            self.failed.set()
        finally:
            self.outputs_queue.put_nowait(None)

    def handle(self, event_type: str, event: dict[str, JsonValue]) -> None:
        response_id = event.get("response_id", "") or self.response_id
        if (
            event_type == "response.created"
            and self.endpoint_settings.profile_name == "cascade"
        ):
            self.response_id = event["response"]["id"]
            self.outputs_queue.put_nowait(
                OutputEvent(kind="created", response_id=self.response_id)
            )
        elif event_type in (
            "sglang.output.pause",
            "sglang.output.resume",
            "sglang.output.stop",
        ):
            if self.controlled_playback:
                self.outputs_queue.put_nowait(
                    OutputEvent(
                        kind=event_type.rsplit(".", 1)[1],
                        response_id=event.get("response_id", ""),
                    )
                )
        elif event_type == "response.output_audio.delta":
            self.response_id = response_id
            item_id = event.get("item_id", "")
            self.response_item_ids[response_id] = item_id
            self.outputs_queue.put_nowait(
                OutputEvent(
                    kind="audio",
                    audio=base64.b64decode(event["delta"]),
                    sample_rate_hz=self.output_rate_hz,
                    response_id=response_id,
                    item_id=item_id,
                    content_index=event.get("content_index", 0),
                )
            )
        elif event_type in TEXT_DELTAS:
            self.outputs_queue.put_nowait(
                OutputEvent(kind="text", text=event["delta"], response_id=response_id)
            )
        elif (
            event_type == "output_audio_buffer.cleared"
            and self.endpoint_settings.profile_name != "cascade"
        ) or (
            event_type == "input_audio_buffer.speech_started"
            and self.endpoint_settings.profile_name == "turn-based"
        ):
            # note (luojiaxuan): turn-based endpoints barge in on user speech, so playback stops at speech_started.
            if self.response_id:
                self.outputs_queue.put_nowait(
                    OutputEvent(
                        kind="cancel",
                        response_id=self.response_id,
                        item_id=self.response_item_ids[self.response_id],
                    )
                )
            else:
                pass
        elif event_type == "response.done":
            response = event["response"]
            status = response.get("status")
            reason = (response.get("status_details") or {}).get("reason")
            if status == "failed" and self.endpoint_settings.profile_name == "cascade":
                raise ResponseFailure(response.get("id", response_id), status, reason)
            if status == "failed" or (
                self.endpoint_settings.profile_name != "cascade"
                and status == "incomplete"
                and reason not in CUT_SHORT_REASONS
            ):
                raise RuntimeError(f"response failed: {response}")
            else:
                self.outputs_queue.put_nowait(
                    OutputEvent(
                        kind="cancel" if status == "cancelled" else "end",
                        response_id=response.get("id", response_id),
                        terminal_status=(
                            (status or "")
                            if self.endpoint_settings.profile_name == "cascade"
                            else ""
                        ),
                        terminal_reason=(
                            (reason or "")
                            if self.endpoint_settings.profile_name == "cascade"
                            else ""
                        ),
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

    async def connect_websocket(self) -> ClientConnection:
        loop = asyncio.get_running_loop()
        deadline_s = loop.time() + self.timeout_s
        while True:
            try:
                return await connect(
                    self.endpoint_settings.endpoint_url,
                    max_size=MAX_MESSAGE_BYTES,
                    compression=None,
                    ping_interval=None,
                    open_timeout=self.timeout_s,
                )
            except InvalidStatus as exc:
                # note (luojiaxuan): a disconnected session holds its slot until its teardown finishes.
                if (
                    exc.response.status_code != HTTPStatus.SERVICE_UNAVAILABLE
                    or loop.time() + HANDSHAKE_RETRY_INTERVAL_S >= deadline_s
                ):
                    raise
                else:
                    await asyncio.sleep(HANDSHAKE_RETRY_INTERVAL_S)
                    self.handshake_retries += 1

    async def open(self) -> None:
        self.websocket = await self.connect_websocket()
        self.receiver = asyncio.create_task(self.receive())
        created = await self.wait_for_event("session.created")
        session_config: dict[str, JsonValue] = dict(output_modalities=["audio"])
        if self.endpoint_settings.profile_name == "cascade":
            mode = self.endpoint_settings.cascade_playback
            if mode is None:
                raise ValueError("Cascade requires an explicit playback mode")
            self.requested = dict(
                priority_output_control=mode != "legacy",
                tentative_barge_in=mode == "tentative",
            )
            support = created["session"].get("sglang") or {}
            for setting in ("priority_output_control", "tentative_barge_in"):
                if self.requested[setting] and not support.get(
                    f"supports_{setting}", False
                ):
                    raise RuntimeError(f"Cascade configuration unavailable: {setting}")
            session_config["sglang"] = self.requested
        if self.profile.protocol == "turn_based":
            session_config["audio"] = {
                "input": {"turn_detection": self.endpoint_settings.turn_detection}
            }
        else:
            pass
        await self.send_event("session.update", session=session_config)
        session = (await self.wait_for_event("session.updated"))["session"]
        self.granted = (session.get("sglang") or {}).get("granted", {})
        if self.endpoint_settings.profile_name == "cascade":
            model = session.get("model")
            if not isinstance(model, str) or not model:
                raise RuntimeError("Cascade session did not report a model identity")
            if (
                self.endpoint_settings.expected_model is not None
                and model != self.endpoint_settings.expected_model
            ):
                raise RuntimeError(
                    f"Cascade model changed: expected {self.endpoint_settings.expected_model}, got {model}"
                )
            self.model = model
            extension = session.get("sglang") or {}
            self.effective = dict(
                priority_output_control=bool(
                    extension.get("priority_output_control")
                    and self.granted.get("supports_priority_output_control")
                ),
                tentative_barge_in=bool(self.granted.get("tentative_barge_in")),
            )
            if self.effective != self.requested:
                raise RuntimeError(
                    f"Cascade configuration rejected: requested={self.requested}, effective={self.effective}"
                )
        audio = session.get("audio", {})
        self.input_rate_hz = (self.granted.get("input_audio_format") or {}).get(
            "rate",
            audio.get("input", {}).get("format", {}).get("rate", self.input_rate_hz),
        )
        self.output_rate_hz = (self.granted.get("output_audio_format") or {}).get(
            "rate",
            audio.get("output", {}).get("format", {}).get("rate", self.output_rate_hz),
        )
        self.negotiated = True

    async def send_audio(self, chunk: bytes, stream_offset_s: float) -> None:
        """Send one 16 kHz chunk that starts at stream_offset_s on the input stream."""
        if self.failure is not None:
            raise self.failure
        else:
            pcm = resample_pcm(chunk, SAMPLE_RATE_HZ, self.input_rate_hz)
            await self.send_event(
                "input_audio_buffer.append",
                audio=base64.b64encode(pcm).decode("ascii"),
                sglang={
                    "seq": self.input_chunk_index,
                    "t_start_ms": stream_offset_s * 1000,
                },
            )
            self.input_chunk_index += 1

    async def report_heard(
        self, item_id: str, item_heard_ms: float, content_index: int = 0
    ) -> None:
        """Tell a turn-based endpoint how much of a cancelled item the user heard; a native one keeps its own account."""
        if self.profile.protocol == "turn_based" and item_id:
            await self.send_event(
                "conversation.item.truncate",
                item_id=item_id,
                content_index=content_index,
                audio_end_ms=int(item_heard_ms),
            )
        else:
            pass

    async def finish(self) -> None:
        await self.send_event("sglang.input_audio.end")
        await self.wait_for_event("sglang.input_audio.drained")

    async def close(self) -> None:
        if self.is_closed:
            return
        else:
            self.is_closed = True
        try:
            if self.websocket is not None and self.failure is None:
                await self.send_event("session.close")
                await self.wait_for_event("session.closed")
            else:
                pass
        finally:
            if self.websocket is not None:
                await self.websocket.close()
            else:
                pass
            if self.receiver is not None:
                self.receiver.cancel()
                await asyncio.gather(self.receiver, return_exceptions=True)
            else:
                pass

    def describe(self) -> dict[str, JsonValue]:
        return dict(
            endpoint=self.endpoint_settings.endpoint_url,
            profile=self.endpoint_settings.profile_name,
            handshake_retries=self.handshake_retries,
            input_rate_hz=self.input_rate_hz,
            output_rate_hz=self.output_rate_hz,
            granted=self.granted,
            requested=self.requested,
            effective=self.effective,
            endpoint_report=self.endpoint_report,
        ) | (
            {"negotiated": self.negotiated, "model": self.model}
            if self.endpoint_settings.profile_name == "cascade"
            else {}
        )
