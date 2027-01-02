"""Strict direct-WebSocket projection of the shared realtime subset."""

import asyncio
import base64
import binascii
import json
import logging
import uuid
from copy import copy
from typing import Protocol

from pydantic import ValidationError
from starlette.status import (
    WS_1000_NORMAL_CLOSURE,
    WS_1008_POLICY_VIOLATION,
    WS_1011_INTERNAL_ERROR,
    WS_1013_TRY_AGAIN_LATER,
)
from starlette.websockets import WebSocket, WebSocketDisconnect

from sglang_omni.admission import ContextExhaustedError, SessionCapacityExhaustedError
from sglang_omni.serve.realtime.constants import (
    CLOSE_REASON_CLIENT_CLOSED,
    CLOSE_REASON_CONTEXT_LIMIT,
    CLOSE_REASON_DISCONNECT,
    CLOSE_REASON_IDLE_TIMEOUT,
    CLOSE_REASON_INTERNAL,
    CLOSE_REASON_OUTPUT_BUDGET_EXHAUSTED,
    CLOSE_REASON_SESSION_IDLE_TIMEOUT,
    CLOSE_REASON_SESSION_UPDATE_TIMEOUT,
    G711_AUDIO_FORMATS,
    G711_SAMPLE_RATE_HZ,
)
from sglang_omni.serve.realtime.control import Closed, ControlEvent, Failure
from sglang_omni.serve.realtime.g711 import G711StreamDecoder
from sglang_omni.serve.realtime.g711_output import G711StreamEncoder
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    AudioFinished,
    ResponseFinished,
)
from sglang_omni.serve.realtime.projection import project_control, project_output
from sglang_omni.serve.realtime.runtime import SessionRuntime
from sglang_omni.serve.realtime.schema import (
    CLIENT_EVENT,
    MAX_EVENT_ID_LENGTH,
    AudioAppendEvent,
    ConversationItemCreateEvent,
    ConversationItemTruncateEvent,
    FunctionCallOutputItem,
    ImageAppendEvent,
    SayEvent,
    SessionUpdateEvent,
)
from sglang_omni.serve.realtime.task_cleanup import cancel_local_tasks
from sglang_omni.serve.realtime.types import (
    PCM16_BYTES_PER_SAMPLE,
    OutputBudgetError,
    ProtocolError,
    failure_code,
)

logger = logging.getLogger(__name__)

MAX_CLOSE_REASON_BYTES = 123
POLICY_CLOSE_REASONS = frozenset(
    {
        CLOSE_REASON_SESSION_UPDATE_TIMEOUT,
        CLOSE_REASON_IDLE_TIMEOUT,
        CLOSE_REASON_SESSION_IDLE_TIMEOUT,
        CLOSE_REASON_CONTEXT_LIMIT,
        CLOSE_REASON_OUTPUT_BUDGET_EXHAUSTED,
        ContextExhaustedError.CODE,
    }
)
RETRY_LATER_CLOSE_REASONS = frozenset({SessionCapacityExhaustedError.CODE})


def reject_nonfinite_number(constant: str) -> float:
    raise ValueError(f"nonfinite JSON number {constant}")


class ReleaseSlot(Protocol):
    def __call__(self) -> None: ...


class SharedRealtimeSession:
    def __init__(self, websocket: WebSocket, runtime: SessionRuntime) -> None:
        self.websocket = websocket
        self.runtime = runtime
        self.session_id = runtime.session_id
        self.input_decoder: G711StreamDecoder | None = None
        # Called before the terminal session.closed event is sent so an immediate
        # reconnect can take the slot this session is about to vacate.
        self.release_slot: ReleaseSlot | None = None

    async def run(self) -> None:
        self.runtime.start()
        reader = asyncio.create_task(self.read())
        sender = asyncio.create_task(self.send())
        runtime_closed = asyncio.create_task(self.runtime.closed_event.wait())
        is_disconnected = False
        try:
            finished_tasks, _ = await asyncio.wait(
                (reader, sender, runtime_closed), return_when=asyncio.FIRST_COMPLETED
            )
            for task in finished_tasks - {runtime_closed}:
                try:
                    has_client_left = task.result() is True
                except WebSocketDisconnect:
                    has_client_left = True
                is_disconnected = is_disconnected or has_client_left
        finally:
            try:
                await self.runtime.close(CLOSE_REASON_DISCONNECT)
                if not is_disconnected and not sender.done():
                    try:
                        await asyncio.wait_for(
                            asyncio.shield(sender),
                            self.runtime.limits.cleanup_timeout_s,
                        )
                    except (asyncio.TimeoutError, WebSocketDisconnect):
                        pass
                else:
                    pass
            finally:
                await cancel_local_tasks(
                    (reader, sender, runtime_closed),
                    self.runtime.limits.cleanup_timeout_s,
                )

    async def teardown(self) -> None:
        await self.runtime.close(CLOSE_REASON_DISCONNECT)

    async def send(self) -> None:
        output_encoders: dict[str, G711StreamEncoder] = {}
        async for envelope in self.runtime.outputs():
            event = envelope.event
            if isinstance(event, ControlEvent):
                server_event = project_control(event)
            else:
                audio_payload = None
                if isinstance(event, AudioDelta):
                    output_format = self.runtime.granted.get("output_audio_format")
                    g711_format = (
                        G711_AUDIO_FORMATS.get(output_format["type"])
                        if output_format
                        else None
                    )
                    if g711_format is not None:
                        encoder = output_encoders.get(event.response_id)
                        if encoder is None:
                            encoder = G711StreamEncoder(
                                g711_format,
                                self.runtime.capabilities.output_sample_rate_hz,
                            )
                            output_encoders[event.response_id] = encoder
                        else:
                            pass
                        audio_payload = encoder.encode(event.pcm)
                        if not audio_payload:
                            del envelope, event, audio_payload
                            continue
                        else:
                            pass
                    else:
                        pass
                elif isinstance(event, (AudioFinished, ResponseFinished)):
                    output_encoders.pop(event.response_id, None)
                else:
                    pass
                server_event = project_output(
                    event,
                    output_modalities=envelope.output_modalities,
                    audio_payload=audio_payload,
                )
            server_event["event_id"] = "evt_" + uuid.uuid4().hex
            if envelope.unit is not None:
                unit = envelope.unit
                server_event.setdefault("sglang", {}).update(
                    {
                        "unit_id": unit.unit_id,
                        "chunk_seq": envelope.chunk_index,
                        "media_time": dict(
                            t_start_ms=self.runtime.capabilities.input_duration_ms(
                                unit.start_sample
                            ),
                            duration_ms=self.runtime.capabilities.input_duration_ms(
                                unit.real_samples
                            ),
                        ),
                    }
                )
                del unit
            else:
                pass
            if isinstance(envelope.event, Closed) and self.release_slot is not None:
                release_slot = self.release_slot
                self.release_slot = None
                release_slot()
            else:
                pass
            self.runtime.output_buffer.before_send(envelope)
            await self.websocket.send_text(json.dumps(server_event, allow_nan=False))
            if not isinstance(event, ControlEvent):
                self.runtime.mark_activity()
            else:
                pass
            self.runtime.output_buffer.sent(envelope)
            del envelope, server_event, event
        close_reason = self.runtime.close_reason
        assert close_reason is not None
        if close_reason in (CLOSE_REASON_CLIENT_CLOSED, CLOSE_REASON_DISCONNECT):
            close_code = WS_1000_NORMAL_CLOSURE
        elif close_reason in POLICY_CLOSE_REASONS:
            close_code = WS_1008_POLICY_VIOLATION
        elif close_reason in RETRY_LATER_CLOSE_REASONS:
            close_code = WS_1013_TRY_AGAIN_LATER
        else:
            close_code = WS_1011_INTERNAL_ERROR
        close_reason = close_reason.encode("utf-8")[:MAX_CLOSE_REASON_BYTES].decode(
            "utf-8", errors="ignore"
        )
        await self.websocket.close(close_code, close_reason)

    async def read(self) -> bool:
        """Returns whether the client disconnected."""
        while self.runtime.state != "CLOSED":
            message = await self.websocket.receive()
            if message["type"] == "websocket.disconnect":
                return True
            else:
                pass
            event_id: str | None = None
            try:
                if message.get("bytes") is not None:
                    raise ProtocolError(
                        "invalid_request", "binary frames are unsupported"
                    )
                else:
                    pass
                try:
                    raw_event = json.loads(
                        message.get("text", ""),
                        parse_constant=reject_nonfinite_number,
                    )
                except (ValueError, TypeError) as exc:
                    raise ProtocolError("invalid_request", "invalid JSON") from exc
                client_event_id = (
                    raw_event.get("event_id") if isinstance(raw_event, dict) else None
                )
                if (
                    isinstance(client_event_id, str)
                    and 0 < len(client_event_id) <= MAX_EVENT_ID_LENGTH
                ):
                    event_id = client_event_id
                else:
                    pass
                try:
                    await self.dispatch(raw_event)
                finally:
                    del raw_event, client_event_id
            except ProtocolError as exc:
                try:
                    self.runtime.notify(
                        Failure(exc.code, str(exc), False, event_id, exc.param)
                    )
                except OutputBudgetError as budget_error:
                    self.runtime.fail(
                        str(budget_error), CLOSE_REASON_OUTPUT_BUDGET_EXHAUSTED
                    )
                    return False
            except Exception as exc:
                code = failure_code(exc)
                logger.error(
                    f"Realtime session {self.session_id} dispatch failed: {exc}",
                    exc_info=code == CLOSE_REASON_INTERNAL,
                )
                self.runtime.fail(str(exc), code, event_id=event_id)
                return False
            del message
        return False

    async def dispatch(self, raw_event: object) -> None:
        try:
            event = CLIENT_EVENT.validate_python(raw_event)
        except ValidationError as exc:
            error = exc.errors()[0]
            code = (
                "not_supported"
                if error["type"] == "union_tag_invalid"
                else "invalid_request"
            )
            raise ProtocolError(
                code, error["msg"], ".".join(str(part) for part in error["loc"])
            ) from exc
        if isinstance(event, SessionUpdateEvent):
            await self.runtime.update(event.session, event.event_id)
        elif isinstance(event, AudioAppendEvent):
            input_format = self.runtime.granted.get("input_audio_format")
            g711_format = (
                G711_AUDIO_FORMATS.get(input_format["type"]) if input_format else None
            )
            max_payload_bytes = self.runtime.limits.max_input_bytes
            if g711_format is not None:
                bytes_per_code = (
                    self.runtime.capabilities.input_sample_rate_hz
                    // G711_SAMPLE_RATE_HZ
                    * PCM16_BYTES_PER_SAMPLE
                )
                max_payload_bytes //= bytes_per_code
            else:
                pass
            max_encoded_audio_chars = (max_payload_bytes + 2) // 3 * 4
            if len(event.audio) > max_encoded_audio_chars:
                raise ProtocolError(
                    "buffer_overflow", "encoded audio exceeds input budget"
                )
            else:
                pass
            try:
                payload = base64.b64decode(event.audio, validate=True)
            except (ValueError, binascii.Error) as exc:
                raise ProtocolError(
                    "invalid_request", "invalid base64 audio", "audio"
                ) from exc
            if g711_format is not None:
                # note (Cole): A rejected append can be retried with the same sequence and decoder history.
                decoder = (
                    G711StreamDecoder(g711_format)
                    if self.input_decoder is None
                    else copy(self.input_decoder)
                )
                pcm = decoder.decode(payload)
            else:
                decoder = None
                pcm = payload
            await self.runtime.append(
                pcm, event.sglang.seq, event.sglang.t_start_ms, event.event_id
            )
            self.input_decoder = decoder
        elif isinstance(event, ImageAppendEvent):
            max_encoded_image_chars = (
                (self.runtime.capabilities.max_image_bytes + 2) // 3 * 4
            )
            if len(event.image) > max_encoded_image_chars:
                raise ProtocolError(
                    "buffer_overflow", "encoded image exceeds input budget"
                )
            else:
                pass
            try:
                image = base64.b64decode(event.image, validate=True)
            except (ValueError, binascii.Error) as exc:
                raise ProtocolError(
                    "invalid_request", "invalid base64 image", "image"
                ) from exc
            await self.runtime.append_image(image, event.sglang.t_ms, event.event_id)
        elif event.type == "input_audio_buffer.clear":
            await self.runtime.clear(event.event_id)
            self.input_decoder = None
        elif event.type == "response.cancel":
            await self.runtime.cancel()
        elif event.type == "input_audio_buffer.commit":
            await self.runtime.commit()
        elif isinstance(event, ConversationItemTruncateEvent):
            await self.runtime.truncate(event.item_id, event.audio_end_ms)
        elif isinstance(event, ConversationItemCreateEvent):
            if isinstance(event.item, FunctionCallOutputItem):
                await self.runtime.answer_call(event.item.call_id, event.item.output)
            else:
                text = "\n".join(part.text for part in event.item.content)
                await self.runtime.create_item(
                    event.item.role, text, wait=False, event_id=event.event_id
                )
        elif isinstance(event, SayEvent):
            await self.runtime.say(event.text)
        elif event.type == "sglang.input_audio.end":
            await self.runtime.end(event.event_id)
        elif event.type == "session.close":
            await self.runtime.close(CLOSE_REASON_CLIENT_CLOSED, event.event_id)
        else:
            self.runtime.require_open()
            raise ProtocolError(
                "not_applicable", "manual turn commands are not granted"
            )
