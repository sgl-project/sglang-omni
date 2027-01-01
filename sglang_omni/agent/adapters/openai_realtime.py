# SPDX-License-Identifier: Apache-2.0
"""GA OpenAI Realtime session handler bridged to AsyncAgentCoordinator."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
from collections.abc import Mapping
from uuid import uuid4

from sglang_omni.agent.adapters.audio_io import (
    EnergyVoiceActivityDetector,
    SpeechSynthesizer,
    Transcriber,
    VadEventKind,
)
from sglang_omni.agent.adapters.openai_audio_client import AudioApiError
from sglang_omni.agent.adapters.realtime_protocol import (
    EventIdGenerator,
    WireSender,
    optional_string,
)
from sglang_omni.agent.adapters.realtime_response import ResponseDriver
from sglang_omni.agent.adapters.session_update import build_session_update_config
from sglang_omni.agent.coordinator import AsyncAgentCoordinator
from sglang_omni.agent.event import EventKind, Priority
from sglang_omni.agent.session import ItemKind, ItemRecord
from sglang_omni.agent.validation import ToolSchemaCatalog

logger = logging.getLogger(__name__)


class OpenAIRealtimeSessionHandler:
    """Speaks GA openai_realtime with one DuplexCUA-compatible realtime client."""

    def __init__(
        self,
        session_id: str,
        model_name: str,
        coordinator: AsyncAgentCoordinator,
        sender: WireSender,
        transcriber: Transcriber,
        synthesizer: SpeechSynthesizer,
        vad: EnergyVoiceActivityDetector | None = None,
        default_voice: str = "default",
    ) -> None:
        self.session_id = session_id
        self.model_name = model_name
        self.coordinator = coordinator
        self.sender = sender
        self.transcriber = transcriber
        self.synthesizer = synthesizer
        self.vad = vad or EnergyVoiceActivityDetector()
        self.event_ids = EventIdGenerator()
        self.driver = ResponseDriver(
            session_id=session_id,
            coordinator=coordinator,
            sender=sender,
            synthesizer=synthesizer,
            event_ids=self.event_ids,
            voice=default_voice,
        )
        self.default_voice = default_voice
        self.voice = default_voice
        self.configured = False
        self.closed = False
        self.instructions = ""
        self.tools: list[dict[str, object]] = []
        self.turn_detection: dict[str, object] = {}
        self.user_speaking = False
        self.utterance_serial = 0
        self.utterance_tasks: set[asyncio.Task[None]] = set[asyncio.Task[None]]()

    async def emit(self, event: dict[str, object]) -> None:
        event.setdefault("event_id", self.event_ids.next_id())
        await self.sender.send(event)

    async def start(self) -> None:
        await self.coordinator.create_session(self.session_id)
        await self.driver.start()
        await self.emit(
            {
                "type": "session.created",
                "session": {
                    "id": self.session_id,
                    "object": "realtime.session",
                    "model": self.model_name,
                    "type": "realtime",
                    "output_modalities": ["audio"],
                },
            }
        )

    async def handle_client_frame(self, raw_text: str) -> None:
        try:
            decoded = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            await self.send_error("invalid_json", f"Invalid JSON frame: {exc}", None)
            return
        if not isinstance(decoded, dict):
            await self.send_error(
                "invalid_request_error", "Expected a JSON object", None
            )
        else:
            fields: Mapping[str, object] = {str(k): v for k, v in decoded.items()}
            await self.handle_client_event(fields)

    async def handle_client_event(self, message: Mapping[str, object]) -> None:
        kind = message.get("type")
        if not isinstance(kind, str):
            await self.send_error(
                "invalid_request_error", "Event type must be a string", None
            )
            return
        else:
            pass
        client_event_id = optional_string(message.get("event_id"))

        if kind == "session.update":
            session_obj = message.get("session")
            if isinstance(session_obj, Mapping):
                await self.handle_session_update(
                    {str(k): v for k, v in session_obj.items()}
                )
            else:
                await self.send_error(
                    "invalid_request_error",
                    "session.update needs session object",
                    client_event_id,
                )
        elif kind == "input_audio_buffer.append":
            await self.handle_audio_append(message)
        elif kind == "input_audio_buffer.clear":
            self.reset_vad()
            await self.emit({"type": "input_audio_buffer.cleared"})
        elif kind == "conversation.item.create":
            await self.handle_item_create(message)
        elif kind == "conversation.item.delete":
            item_id = optional_string(message.get("item_id"))
            if item_id is not None:
                await self.coordinator.delete_item(self.session_id, item_id)
                await self.emit(
                    {"type": "conversation.item.deleted", "item_id": item_id}
                )
            else:
                await self.send_error(
                    "invalid_request_error", "delete requires item_id", client_event_id
                )
        elif kind == "conversation.item.truncate":
            await self.handle_item_truncate(message)
        elif kind == "response.create":
            await self.handle_response_create(client_event_id)
        elif kind == "response.cancel":
            await self.driver.interrupt("client_cancelled")
        else:
            await self.send_error(
                "invalid_request_error", f"Unsupported event type {kind}", None
            )

    def reset_vad(self) -> None:
        self.vad = EnergyVoiceActivityDetector(
            sample_rate_hz=self.vad.sample_rate_hz,
            frame_ms=self.vad.frame_ms,
            silence_duration_ms=self.vad.silence_duration_ms,
            min_speech_ms=self.vad.min_speech_ms,
            rms_threshold=self.vad.rms_threshold,
        )
        self.user_speaking = False

    async def send_error(
        self, error_type: str, message: str, client_event_id: str | None
    ) -> None:
        error_obj: dict[str, object] = {"type": error_type, "message": message}
        if error_type == "invalid_request_error":
            error_obj["code"] = "invalid_value"
        else:
            pass
        payload: dict[str, object] = {"type": "error", "error": error_obj}
        if client_event_id is not None:
            error_obj["event_id"] = client_event_id
            payload["event_id"] = client_event_id
        else:
            pass
        await self.emit(payload)

    async def handle_session_update(self, session_obj: dict[str, object]) -> None:
        config = build_session_update_config(
            session_obj, self.default_voice, self.model_name
        )
        self.voice = config.voice
        self.tools = config.tools
        self.instructions = config.instructions
        self.turn_detection = config.turn_detection
        self.driver.voice = config.voice
        self.configured = True
        silence_ms = config.turn_detection.get("silence_duration_ms")
        if isinstance(silence_ms, (int, float)) and not isinstance(silence_ms, bool):
            self.vad.silence_duration_ms = max(int(silence_ms), 100)
        else:
            pass
        await self.coordinator.sessions.set_instructions(
            self.session_id, config.instructions
        )
        catalog = ToolSchemaCatalog()
        catalog.schemas = config.schemas
        self.coordinator.set_session_schema_validator(
            self.session_id, catalog.error_for
        )
        configure_tools = getattr(self.coordinator.backend, "configure_tools", None)
        if callable(configure_tools):
            await configure_tools(self.session_id, self.tools, self.instructions)
        else:
            pass
        await self.emit({"type": "session.updated", "session": config.echo})

    async def handle_audio_append(self, message: Mapping[str, object]) -> None:
        audio_b64 = optional_string(message.get("audio"))
        if audio_b64 is None:
            await self.send_error(
                "invalid_request_error", "append requires base64 audio", None
            )
            return
        else:
            pass
        try:
            pcm_bytes = base64.b64decode(audio_b64)
        except (binascii.Error, ValueError) as exc:
            await self.send_error(
                "invalid_request_error", f"Invalid base64 audio: {exc}", None
            )
            return

        for vad_event in self.vad.feed(pcm_bytes):
            payload: dict[str, object] = {"item_id": vad_event.item_id}
            if vad_event.kind == VadEventKind.SPEECH_STARTED:
                self.user_speaking = True
                payload["audio_start_ms"] = vad_event.position_ms
                await self.emit(
                    {"type": "input_audio_buffer.speech_started", **payload}
                )
                await self.coordinator.emit_typed_event(
                    self.coordinator.stamped_event(
                        self.session_id, EventKind.SPEECH_STARTED, Priority.P1, payload
                    )
                )
                if self.turn_detection.get("interrupt_response", True) is not False:
                    await self.driver.interrupt("barge_in", EventKind.USER_STOP)
                else:
                    pass
            elif vad_event.kind == VadEventKind.SPEECH_STOPPED:
                self.user_speaking = False
                payload["audio_end_ms"] = vad_event.position_ms
                await self.emit(
                    {"type": "input_audio_buffer.speech_stopped", **payload}
                )
                await self.coordinator.emit_typed_event(
                    self.coordinator.stamped_event(
                        self.session_id, EventKind.SPEECH_ENDED, Priority.P1, payload
                    )
                )
                if vad_event.segment is not None:
                    self.schedule_utterance_asr(
                        vad_event.item_id, vad_event.segment.pcm_bytes
                    )
                else:
                    pass
            else:
                pass

    def schedule_utterance_asr(self, item_id: str, pcm_bytes: bytes) -> None:
        self.utterance_serial += 1
        serial = self.utterance_serial
        task = asyncio.create_task(self.run_utterance_asr(serial, item_id, pcm_bytes))
        self.utterance_tasks.add(task)
        task.add_done_callback(self.utterance_tasks.discard)

    async def run_utterance_asr(
        self, serial: int, item_id: str, pcm_bytes: bytes
    ) -> None:
        epoch_at_start = (
            await self.coordinator.sessions.get_snapshot(self.session_id)
        ).current_epoch
        try:
            transcript = await self.transcriber.transcribe(
                pcm_bytes, self.vad.sample_rate_hz
            )
        except AudioApiError as exc:
            logger.warning(
                f"External ASR failed for {self.session_id}; skipping turn: {exc}"
            )
            return
        if self.closed:
            return
        else:
            pass
        snapshot = await self.coordinator.sessions.get_snapshot(self.session_id)
        if serial != self.utterance_serial or snapshot.current_epoch != epoch_at_start:
            logger.info(
                f"Dropping stale ASR result for utterance {serial} in {self.session_id}"
            )
            return
        else:
            pass
        if not transcript:
            return
        else:
            pass
        await self.coordinator.record_item(
            self.session_id,
            ItemRecord(
                item_id=item_id,
                item_type=ItemKind.MESSAGE,
                role="user",
                text=transcript,
                epoch=snapshot.current_epoch,
            ),
        )
        await self.emit(
            {
                "type": "conversation.item.created",
                "item": {
                    "id": item_id,
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": transcript}],
                },
            }
        )
        await self.emit(
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "item_id": item_id,
                "transcript": transcript,
            }
        )
        if self.turn_detection.get("create_response", True) is not False:
            await self.driver.start_or_defer_response(transcript)
        else:
            pass

    async def handle_item_create(self, message: Mapping[str, object]) -> None:
        item_raw = message.get("item")
        if not isinstance(item_raw, Mapping):
            await self.send_error(
                "invalid_request_error", "item.create requires item object", None
            )
            return
        else:
            pass
        item_id_raw = optional_string(item_raw.get("id"))
        item_id = item_id_raw if item_id_raw else f"item_{uuid4().hex}"
        previous_item_id = optional_string(message.get("previous_item_id"))
        item_type = optional_string(item_raw.get("type"))
        snapshot = await self.coordinator.sessions.get_snapshot(self.session_id)

        if item_type == "function_call_output":
            call_id = optional_string(item_raw.get("call_id")) or ""
            output_text = optional_string(item_raw.get("output")) or ""
            img_bytes = extract_image_bytes(item_raw.get("image_url"))
            if img_bytes is not None:
                set_img = getattr(self.coordinator.backend, "set_pending_image", None)
                if callable(set_img):
                    set_img(self.session_id, img_bytes)
                else:
                    pass
            else:
                pass
            await self.coordinator.record_item(
                self.session_id,
                ItemRecord(
                    item_id=item_id,
                    item_type=ItemKind.FUNCTION_CALL_OUTPUT,
                    call_id=call_id,
                    text=output_text,
                    epoch=snapshot.current_epoch,
                ),
                previous_item_id,
            )
            if self.coordinator.transactions.get_by_call_id(call_id) is not None:
                await self.coordinator.receive_tool_result(
                    self.session_id, call_id, output_text
                )
            else:
                pass
        elif item_type == "message":
            text = extract_message_text(item_raw.get("content"))
            img_bytes = extract_content_image_bytes(item_raw.get("content"))
            if img_bytes is not None:
                set_img = getattr(self.coordinator.backend, "set_pending_image", None)
                if callable(set_img):
                    set_img(self.session_id, img_bytes)
                else:
                    pass
            else:
                pass
            role = optional_string(item_raw.get("role")) or "user"
            await self.coordinator.record_item(
                self.session_id,
                ItemRecord(
                    item_id=item_id,
                    item_type=ItemKind.MESSAGE,
                    role=role,
                    text=text,
                    epoch=snapshot.current_epoch,
                ),
                previous_item_id,
            )
        else:
            await self.send_error(
                "invalid_request_error", f"Unsupported item type {item_type}", None
            )
            return

        normalized_item = {str(k): v for k, v in item_raw.items()}
        normalized_item["id"] = item_id
        await self.emit({"type": "conversation.item.created", "item": normalized_item})

        if item_type == "message" and normalized_item.get("role") == "user":
            cue = extract_message_text(item_raw.get("content")) or "Continue."
            await self.driver.start_or_defer_response(cue)
        else:
            pass

    async def handle_item_truncate(self, message: Mapping[str, object]) -> None:
        item_id = optional_string(message.get("item_id"))
        audio_end = message.get("audio_end_ms")
        content_index = message.get("content_index", 0)
        if (
            item_id is not None
            and isinstance(audio_end, (int, float))
            and not isinstance(audio_end, bool)
        ):
            await self.coordinator.truncate_item(
                self.session_id, item_id, float(audio_end)
            )
            await self.emit(
                {
                    "type": "conversation.item.truncated",
                    "item_id": item_id,
                    "content_index": content_index,
                    "audio_end_ms": audio_end,
                }
            )
        else:
            await self.send_error(
                "invalid_request_error", "truncate needs item_id and audio_end_ms", None
            )

    async def handle_response_create(self, client_event_id: str | None) -> None:
        if self.closed:
            await self.send_error(
                "session_expired", "Session is closed", client_event_id
            )
        else:
            await self.driver.start_or_defer_response(
                "Continue based on the latest tool results."
            )

    async def close(self) -> None:
        if self.closed:
            return
        else:
            pass
        self.closed = True
        for task in list(self.utterance_tasks):
            task.cancel()
        if self.utterance_tasks:
            await asyncio.gather(*list(self.utterance_tasks), return_exceptions=True)
        else:
            pass
        self.utterance_tasks.clear()
        await self.driver.stop()
        await self.coordinator.close_session(self.session_id)


def extract_image_bytes(raw_url: object) -> bytes | None:
    if isinstance(raw_url, Mapping):
        url = optional_string(raw_url.get("url"))
    else:
        url = optional_string(raw_url)
    if url is None or not url.startswith("data:image/"):
        return None
    else:
        pass
    _, sep, b64_part = url.partition(";base64,")
    if not sep or not b64_part:
        return None
    else:
        pass
    try:
        return base64.b64decode(b64_part)
    except (binascii.Error, ValueError):
        return None


def extract_content_image_bytes(content: object) -> bytes | None:
    found: bytes | None = None
    if isinstance(content, list):
        for part in content:
            if isinstance(part, Mapping) and part.get("type") == "input_image":
                decoded = extract_image_bytes(part.get("image_url"))
                if decoded is not None:
                    found = decoded
                else:
                    pass
            else:
                pass
    else:
        pass
    return found


def extract_message_text(content: object) -> str:
    parts: list[str] = []
    if isinstance(content, list):
        for part in content:
            if isinstance(part, Mapping):
                text = optional_string(part.get("text"))
                if text is not None:
                    parts.append(text)
                else:
                    pass
            else:
                pass
    else:
        pass
    return "\n".join(parts)
