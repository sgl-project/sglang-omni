# SPDX-License-Identifier: Apache-2.0
"""AmphionLive custom WebSocket compatibility adapter over the SGLang-Omni Client."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import statistics
import time
import uuid
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import JsonValue
from starlette.websockets import WebSocketState

from sglang_omni.admission import QueueFullError
from sglang_omni.client.client import Client
from sglang_omni.models.amphionlive.config import AmphionLivePipelineConfig
from sglang_omni.models.amphionlive.realtime import (
    AmphionLiveFrameOutput,
    TalkerSpeakingFeedbackState,
    discover_packaged_voices,
    parse_amphionlive_output_chunk,
    sync_talker_speaking_to_thinker,
)
from sglang_omni.models.amphionlive.spec import (
    AMPHIONLIVE_INSERT_FORMAT,
    FRAME_DURATION_MS,
    FRAME_SAMPLES,
    INPUT_SAMPLE_RATE_HZ,
    PCM16_BYTES_PER_SAMPLE,
    PromptLanguage,
    SessionMode,
)
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import SessionIdentity, SessionLimits, TimedChunk

logger = logging.getLogger(__name__)

FRAME_BYTES = FRAME_SAMPLES * PCM16_BYTES_PER_SAMPLE
STATS_INTERVAL_FRAMES = 25
MAX_SPOKEN_TOOL_CHARS = 600
MIN_VOICE_SAMPLE_BYTES = int(1.5 * INPUT_SAMPLE_RATE_HZ) * PCM16_BYTES_PER_SAMPLE
MAX_VOICE_SAMPLE_BYTES = 12 * INPUT_SAMPLE_RATE_HZ * PCM16_BYTES_PER_SAMPLE
METRIC_WINDOW_SIZE = 256
MAX_QUEUED_CHUNKS = 256
SESSION_DRAIN_TIMEOUT_S = 30.0
SESSION_CLOSE_TIMEOUT_S = 15.0
MAX_WAVE_WAIT_S = 0.25

InsertRole = Literal["user", "tool"]
SessionParamValue = JsonValue | bytes


@dataclass(frozen=True, kw_only=True)
class AmphionLiveStartMessage:
    """Validated client session.start parameters."""

    mode: SessionMode
    prompt_language: PromptLanguage
    memories: tuple[str, ...]
    voice: str
    voice_sample_pcm16: bytes | None
    instructions: str | None
    base_prompt: bool
    without_tools: tuple[str, ...]
    decode: dict[str, JsonValue]
    idle_pause: bool


@dataclass(frozen=True, kw_only=True)
class AmphionLiveInsertMessage:
    """Validated client input.text user or tool insert."""

    role: InsertRole
    text: str
    spoken: str | None


@dataclass(frozen=True, kw_only=True)
class QueuedInputItem:
    """One framed audio or text chunk awaiting coordinator submission."""

    chunk: TimedChunk
    arrival_time_s: float


@dataclass(kw_only=True)
class AmphionLiveSessionState:
    """Per-connection mutable metrics and active reply tracking."""

    session_id: str
    frame_count: int = 0
    is_speaking: bool = False
    active_reply_text: str = ""
    frame_latencies_ms: deque[float] = field(
        default_factory=lambda: deque(maxlen=METRIC_WINDOW_SIZE)
    )
    input_lags_ms: deque[float] = field(
        default_factory=lambda: deque(maxlen=METRIC_WINDOW_SIZE)
    )
    talker_feedback: TalkerSpeakingFeedbackState = field(
        default_factory=TalkerSpeakingFeedbackState
    )


def normalize_json_scalar_or_list(raw_value: object, field_name: str) -> JsonValue:
    if raw_value is None or isinstance(raw_value, (str, bool, int, float)):
        return raw_value
    elif isinstance(raw_value, list):
        return [
            normalize_json_scalar_or_list(element, field_name) for element in raw_value
        ]
    elif isinstance(raw_value, Mapping):
        result: dict[str, JsonValue] = {}
        for entry_key, entry_value in raw_value.items():
            if not isinstance(entry_key, str):
                raise ValueError(f"{field_name} keys must be strings")
            else:
                result[entry_key] = normalize_json_scalar_or_list(
                    entry_value, field_name
                )
        return result
    else:
        raise ValueError(f"{field_name} contains unsupported JSON value")


def parse_string_list(raw_value: object, field_name: str) -> tuple[str, ...]:
    if raw_value is None:
        return ()
    elif not isinstance(raw_value, list):
        raise ValueError(f"{field_name} must be a list of strings")
    else:
        pass
    entries: list[str] = []
    for element in raw_value:
        if not isinstance(element, str):
            raise ValueError(f"{field_name} entries must be strings")
        else:
            entries.append(element)
    return tuple(entries)


def decode_voice_sample(raw_sample: object) -> bytes | None:
    if raw_sample is None:
        return None
    elif not isinstance(raw_sample, str):
        raise ValueError("voice_sample must be a base64-encoded PCM16 string")
    else:
        pass
    try:
        pcm_bytes = base64.b64decode(raw_sample, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("voice_sample is not valid base64") from exc
    if len(pcm_bytes) % PCM16_BYTES_PER_SAMPLE != 0:
        raise ValueError("voice_sample must have even PCM16 byte length")
    elif not MIN_VOICE_SAMPLE_BYTES <= len(pcm_bytes) <= MAX_VOICE_SAMPLE_BYTES:
        raise ValueError("voice_sample duration must be between 1.5 and 12 seconds")
    else:
        return pcm_bytes


def parse_start_message(
    raw_message: object,
    pipeline_config: AmphionLivePipelineConfig,
) -> AmphionLiveStartMessage:
    """Validate the opening session.start JSON frame."""
    if not isinstance(raw_message, Mapping):
        raise ValueError("session.start must be a JSON object")
    elif raw_message.get("type") != "session.start":
        raise ValueError("First WebSocket message must have type session.start")
    else:
        pass

    raw_mode = raw_message.get("mode", pipeline_config.default_mode)
    mode: SessionMode
    if raw_mode == "qa":
        mode = "qa"
    elif raw_mode == "delegation":
        mode = "delegation"
    else:
        raise ValueError(f"Unsupported session mode {raw_mode!r}")

    raw_language = raw_message.get(
        "prompt_language", pipeline_config.default_prompt_language
    )
    prompt_language: PromptLanguage
    if raw_language == "en":
        prompt_language = "en"
    elif raw_language == "zh":
        prompt_language = "zh"
    else:
        raise ValueError(f"Unsupported prompt_language {raw_language!r}")

    raw_voice = raw_message.get("voice")
    packaged_voices = discover_packaged_voices(pipeline_config.model_path)
    if isinstance(raw_voice, str) and raw_voice in packaged_voices:
        selected_voice = raw_voice
    else:
        selected_voice = pipeline_config.default_voice

    voice_sample_pcm16 = decode_voice_sample(raw_message.get("voice_sample"))
    raw_instructions = raw_message.get("instructions")
    if raw_instructions is None:
        instructions: str | None = None
    elif isinstance(raw_instructions, str):
        instructions = raw_instructions
    else:
        raise ValueError("instructions must be a string or null")

    raw_base_prompt = raw_message.get("base_prompt", True)
    if not isinstance(raw_base_prompt, bool):
        raise ValueError("base_prompt must be a boolean")
    else:
        pass

    raw_idle_pause = raw_message.get("idle_pause", pipeline_config.idle_pause)
    if not isinstance(raw_idle_pause, bool):
        raise ValueError("idle_pause must be a boolean")
    else:
        pass

    decode_overrides = pipeline_config.decode.to_override_dict()
    raw_decode = raw_message.get("decode")
    if raw_decode is None:
        pass
    elif isinstance(raw_decode, Mapping):
        for override_name, override_value in raw_decode.items():
            if not isinstance(override_name, str):
                raise ValueError("decode keys must be strings")
            else:
                decode_overrides[override_name] = normalize_json_scalar_or_list(
                    override_value, f"decode.{override_name}"
                )
    else:
        raise ValueError("decode must be a JSON object")

    return AmphionLiveStartMessage(
        mode=mode,
        prompt_language=prompt_language,
        memories=parse_string_list(raw_message.get("memories"), "memories"),
        voice=selected_voice,
        voice_sample_pcm16=voice_sample_pcm16,
        instructions=instructions,
        base_prompt=raw_base_prompt,
        without_tools=parse_string_list(
            raw_message.get("without_tools"), "without_tools"
        ),
        decode=decode_overrides,
        idle_pause=raw_idle_pause,
    )


def parse_insert_message(raw_message: Mapping[str, object]) -> AmphionLiveInsertMessage:
    """Validate an input.text user or tool insert message."""
    raw_role = raw_message.get("role")
    role: InsertRole
    if raw_role == "user":
        role = "user"
    elif raw_role == "tool":
        role = "tool"
    else:
        raise ValueError("input.text role must be user or tool")

    raw_text = raw_message.get("text")
    if not isinstance(raw_text, str) or not raw_text:
        raise ValueError("input.text requires non-empty text")
    else:
        pass

    raw_spoken = raw_message.get("spoken")
    if raw_spoken is None:
        spoken: str | None = None
    elif (
        role != "tool"
        or not isinstance(raw_spoken, str)
        or not 0 < len(raw_spoken) <= MAX_SPOKEN_TOOL_CHARS
        or not raw_text.startswith("result ")
    ):
        raise ValueError("invalid spoken tool result")
    else:
        spoken = raw_spoken
    return AmphionLiveInsertMessage(role=role, text=raw_text, spoken=spoken)


def percentile_ms(samples: deque[float], quantile: float) -> float:
    if not samples:
        return 0.0
    else:
        ordered = sorted(samples)
        index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * quantile))))
        return round(ordered[index], 2)


def build_wire_messages_for_frame(
    frame_output: AmphionLiveFrameOutput,
    session_state: AmphionLiveSessionState,
) -> list[dict[str, JsonValue] | bytes]:
    """Return JSON events and PCM16 patches in wire order for one frame."""
    wire_messages: list[dict[str, JsonValue] | bytes] = []

    if frame_output.previous_reply_finished:
        wire_messages.append(
            {
                "type": "reply.done",
                "frame": frame_output.frame_index,
                "reason": frame_output.previous_reply_done_reason or "next_reply",
                "text": frame_output.previous_reply_text
                or session_state.active_reply_text,
            }
        )
        session_state.is_speaking = False
        session_state.active_reply_text = ""
    else:
        pass

    if frame_output.reply_started:
        started_event: dict[str, JsonValue] = {
            "type": "reply.started",
            "frame": frame_output.frame_index,
        }
        if frame_output.reply_forced:
            started_event["forced"] = True
        else:
            pass
        wire_messages.append(started_event)
        session_state.is_speaking = True
        session_state.active_reply_text = ""
    else:
        pass

    if frame_output.text_delta:
        session_state.active_reply_text += frame_output.text_delta
        wire_messages.append(
            {
                "type": "reply.text",
                "frame": frame_output.frame_index,
                "delta": frame_output.text_delta,
            }
        )
    else:
        pass

    wire_messages.extend(frame_output.pcm_patches)

    for tool_call in frame_output.tool_calls:
        tool_arguments: dict[str, JsonValue] = {
            argument_name: argument_value
            for argument_name, argument_value in tool_call.arguments.items()
        }
        wire_messages.append(
            {
                "type": "tool_call",
                "frame": frame_output.frame_index,
                "name": tool_call.name,
                "arguments": tool_arguments,
                "text": tool_call.text,
            }
        )

    if frame_output.yield_fired:
        wire_messages.append(
            {
                "type": "yield",
                "frame": frame_output.frame_index,
                "prob": frame_output.yield_prob,
            }
        )
        if frame_output.reply_finished or session_state.is_speaking:
            wire_messages.append(
                {
                    "type": "reply.done",
                    "frame": frame_output.frame_index,
                    "reason": frame_output.reply_done_reason or "yield",
                    "text": frame_output.reply_text or session_state.active_reply_text,
                }
            )
            session_state.is_speaking = False
            session_state.active_reply_text = ""
        else:
            pass
    elif frame_output.reply_finished:
        wire_messages.append(
            {
                "type": "reply.done",
                "frame": frame_output.frame_index,
                "reason": frame_output.reply_done_reason or "eos",
                "text": frame_output.reply_text or session_state.active_reply_text,
            }
        )
        session_state.is_speaking = False
        session_state.active_reply_text = ""
    else:
        pass

    return wire_messages


def is_websocket_connected(websocket: WebSocket) -> bool:
    """Return whether both client and server sides of the WebSocket remain connected."""
    return (
        websocket.application_state == WebSocketState.CONNECTED
        and websocket.client_state == WebSocketState.CONNECTED
    )


class FrameWaveCoalescer:
    """Coalesce concurrent 80 ms session frames into synchronized pipeline waves."""

    def __init__(self, coalesce_ms: float) -> None:
        self.coalesce_s = max(0.0, float(coalesce_ms)) / 1000.0
        self.streaming_sessions: set[str] = set()
        self.wave_idle = asyncio.Event()
        self.wave_idle.set()
        self.in_flight_count = 0
        self.waiting_futures: dict[str, asyncio.Future[bool]] = {}
        self.timer_task: asyncio.Task[None] | None = None

    def register_session(self, session_id: str) -> None:
        self.streaming_sessions.add(session_id)

    def unregister_session(self, session_id: str) -> None:
        self.streaming_sessions.discard(session_id)
        waiter = self.waiting_futures.pop(session_id, None)
        if waiter is not None and not waiter.done():
            waiter.set_result(False)
        else:
            pass
        self.maybe_release_early()

    def maybe_release_early(self) -> None:
        target_count = len(self.streaming_sessions)
        if self.waiting_futures and (
            target_count <= 1 or len(self.waiting_futures) >= target_count
        ):
            self.release_wave()
        else:
            pass

    def release_wave(self) -> None:
        if self.timer_task is not None and not self.timer_task.done():
            current = asyncio.current_task()
            if self.timer_task is not current:
                self.timer_task.cancel()
            else:
                pass
        else:
            pass
        self.timer_task = None
        if not self.waiting_futures:
            return
        else:
            pass
        waiters = list(self.waiting_futures.values())
        self.waiting_futures.clear()
        active_waiters = [waiter for waiter in waiters if not waiter.done()]
        if not active_waiters:
            return
        else:
            pass
        self.in_flight_count += len(active_waiters)
        self.wave_idle.clear()
        for waiter in active_waiters:
            waiter.set_result(True)

    async def run_coalesce_timer(self) -> None:
        try:
            await asyncio.sleep(self.coalesce_s)
            self.release_wave()
        except asyncio.CancelledError:
            return

    async def enter_wave(self, session_id: str) -> bool:
        if self.coalesce_s <= 0.0 or len(self.streaming_sessions) <= 1:
            return False
        else:
            pass
        if not self.wave_idle.is_set():
            try:
                await asyncio.wait_for(self.wave_idle.wait(), timeout=MAX_WAVE_WAIT_S)
            except TimeoutError:
                pass
        else:
            pass
        if len(self.streaming_sessions) <= 1:
            return False
        else:
            pass
        loop = asyncio.get_running_loop()
        waiter: asyncio.Future[bool] = loop.create_future()
        self.waiting_futures[session_id] = waiter
        if len(self.waiting_futures) >= len(self.streaming_sessions):
            self.release_wave()
        elif self.timer_task is None or self.timer_task.done():
            self.timer_task = asyncio.create_task(self.run_coalesce_timer())
        else:
            pass
        try:
            return await waiter
        except asyncio.CancelledError:
            removed = self.waiting_futures.pop(session_id, None)
            if (
                removed is None
                and waiter.done()
                and not waiter.cancelled()
                and waiter.result()
            ):
                self.leave_wave()
            else:
                self.maybe_release_early()
            raise

    def leave_wave(self) -> None:
        if self.in_flight_count > 0:
            self.in_flight_count -= 1
        else:
            pass
        if self.in_flight_count == 0:
            self.wave_idle.set()
        else:
            pass


class AmphionLiveWebSocketAdapter:
    """Serve the AmphionLive binary/JSON WebSocket protocol over SGLang-Omni Client."""

    def __init__(
        self,
        client: Client,
        pipeline_config: AmphionLivePipelineConfig,
        *,
        session_limits: SessionLimits | None = None,
    ) -> None:
        self.client = client
        self.pipeline_config = pipeline_config
        self.session_limits = (
            session_limits if session_limits is not None else SessionLimits()
        )
        self.active_sessions: dict[str, AmphionLiveSessionState] = {}
        self.recent_frame_latencies_ms: deque[float] = deque(maxlen=METRIC_WINDOW_SIZE)
        self.recent_input_lags_ms: deque[float] = deque(maxlen=METRIC_WINDOW_SIZE)
        self.wave_coalescer = FrameWaveCoalescer(pipeline_config.coalesce_ms)

    def healthz_payload(self) -> dict[str, JsonValue]:
        health = self.client.health()
        return {"ok": bool(health.get("running", False))}

    def status_payload(self) -> dict[str, JsonValue]:
        speaking_count = sum(
            1 for state in self.active_sessions.values() if state.is_speaking
        )
        model_label = Path(self.pipeline_config.model_path).name
        return {
            "active_sessions": len(self.active_sessions),
            "capacity": self.pipeline_config.max_sessions,
            "speaking": speaking_count,
            "frame_ms_p50": percentile_ms(self.recent_frame_latencies_ms, 0.50),
            "frame_ms_p99": percentile_ms(self.recent_frame_latencies_ms, 0.99),
            "input_lag_ms_p50": percentile_ms(self.recent_input_lags_ms, 0.50),
            "input_lag_ms_p99": percentile_ms(self.recent_input_lags_ms, 0.99),
            "model": model_label,
        }

    def build_open_request(self, start_message: AmphionLiveStartMessage) -> OmniRequest:
        params: dict[str, SessionParamValue] = {
            "mode": start_message.mode,
            "prompt_language": start_message.prompt_language,
            "instructions": start_message.instructions,
            "base_prompt": start_message.base_prompt,
            "memories": list(start_message.memories),
            "without_tools": list(start_message.without_tools),
            "voice": start_message.voice,
            "voice_sample_wav": None,
            "voice_sample_pcm16": start_message.voice_sample_pcm16,
            "decode": dict(start_message.decode),
            "idle_pause": start_message.idle_pause,
        }
        return OmniRequest(inputs=None, params=params)

    async def send_json(
        self, websocket: WebSocket, event: dict[str, JsonValue]
    ) -> None:
        if is_websocket_connected(websocket):
            await websocket.send_text(json.dumps(event, ensure_ascii=False))
        else:
            pass

    async def send_error(self, websocket: WebSocket, message: str) -> None:
        try:
            await self.send_json(websocket, {"type": "error", "message": message})
        except (WebSocketDisconnect, RuntimeError):
            pass

    async def handle_websocket(self, websocket: WebSocket) -> None:
        await websocket.accept()
        if len(self.active_sessions) >= self.pipeline_config.max_sessions:
            await self.send_error(websocket, "server full")
            if is_websocket_connected(websocket):
                try:
                    await websocket.close()
                except (WebSocketDisconnect, RuntimeError):
                    pass
            else:
                pass
            return
        else:
            pass

        session_id = f"amphionlive-ws-{uuid.uuid4().hex}"
        session_state = AmphionLiveSessionState(session_id=session_id)
        self.active_sessions[session_id] = session_state
        session_identity: SessionIdentity | None = None

        try:
            try:
                opening_frame = await asyncio.wait_for(
                    websocket.receive(), timeout=self.session_limits.operation_timeout_s
                )
            except asyncio.TimeoutError:
                await self.send_error(websocket, "Timed out waiting for session.start")
                return
            if opening_frame["type"] == "websocket.disconnect":
                return
            elif opening_frame.get("text") is None:
                await self.send_error(websocket, "first message must be JSON text")
                if is_websocket_connected(websocket):
                    try:
                        await websocket.close()
                    except (WebSocketDisconnect, RuntimeError):
                        pass
                else:
                    pass
                return
            else:
                pass
            raw_start = json.loads(opening_frame["text"])
            start_message = parse_start_message(raw_start, self.pipeline_config)
            session_identity = await self.client.open_session(
                self.build_open_request(start_message),
                limits=self.session_limits,
                session_id=session_id,
            )

            ready_voice = (
                "clone"
                if start_message.voice_sample_pcm16 is not None
                else start_message.voice
            )
            await self.send_json(
                websocket,
                {
                    "type": "session.ready",
                    "mode": start_message.mode,
                    "prompt_language": start_message.prompt_language,
                    "input_sample_rate": INPUT_SAMPLE_RATE_HZ,
                    "output_sample_rate": self.pipeline_config.output_sample_rate_hz,
                    "frame_ms": FRAME_DURATION_MS,
                    "voice": ready_voice,
                    "model": Path(self.pipeline_config.model_path).name,
                    "idle_pause": start_message.idle_pause,
                    "interruption": "model_yield",
                    "decode": dict(start_message.decode),
                },
            )
            await self.run_session_loop(websocket, session_identity, session_state)
        except WebSocketDisconnect:
            pass
        except QueueFullError:
            logger.warning(f"AmphionLive WS {session_id} rejected: backend queue full")
            await self.send_error(websocket, "server full")
        except (ValueError, json.JSONDecodeError) as exc:
            logger.warning(f"AmphionLive WS {session_id} protocol error: {exc}")
            await self.send_error(websocket, str(exc))
        except Exception as exc:
            logger.exception(f"AmphionLive WS {session_id} failed")
            await self.send_error(websocket, str(exc))
        finally:
            try:
                if session_identity is not None:
                    try:
                        await asyncio.wait_for(
                            self.client.close_session(session_identity),
                            timeout=SESSION_CLOSE_TIMEOUT_S,
                        )
                    except Exception:
                        logger.exception(
                            f"Failed to close AmphionLive WS session {session_id}"
                        )
                else:
                    pass
            finally:
                self.wave_coalescer.unregister_session(session_id)
                self.active_sessions.pop(session_id, None)
            if is_websocket_connected(websocket):
                try:
                    await websocket.close()
                except (WebSocketDisconnect, RuntimeError):
                    pass
            else:
                pass

    async def run_session_loop(
        self,
        websocket: WebSocket,
        session_identity: SessionIdentity,
        session_state: AmphionLiveSessionState,
    ) -> None:
        pending_items: deque[QueuedInputItem] = deque()
        input_wake = asyncio.Event()
        input_closed = False
        client_disconnected = False
        active_unit_done: dict[int, asyncio.Future[None]] = {}
        reader_error: list[BaseException] = []
        is_closing = False

        def enqueue_item(item: QueuedInputItem) -> None:
            if len(pending_items) >= MAX_QUEUED_CHUNKS:
                raise RuntimeError("session input backlog exceeded")
            else:
                pass
            pending_items.append(item)
            input_wake.set()

        async def receive_client_frames() -> None:
            nonlocal input_closed, client_disconnected
            pcm_buffer = bytearray()
            next_input_seq = 0
            audio_frame_index = 0
            try:
                while True:
                    incoming = await websocket.receive()
                    if incoming["type"] == "websocket.disconnect":
                        client_disconnected = True
                        pending_items.clear()
                        break
                    else:
                        pass

                    raw_bytes = incoming.get("bytes")
                    if raw_bytes is not None:
                        pcm_buffer.extend(raw_bytes)
                        now_s = time.monotonic()
                        while len(pcm_buffer) >= FRAME_BYTES:
                            frame_bytes = bytes(pcm_buffer[:FRAME_BYTES])
                            pcm_buffer = pcm_buffer[FRAME_BYTES:]
                            timed_chunk = TimedChunk(
                                modality="audio",
                                t_start_ms=float(audio_frame_index * FRAME_DURATION_MS),
                                duration_ms=float(FRAME_DURATION_MS),
                                seq=next_input_seq,
                                payload=frame_bytes,
                                format="pcm16",
                                eos=False,
                            )
                            next_input_seq += 1
                            audio_frame_index += 1
                            enqueue_item(
                                QueuedInputItem(chunk=timed_chunk, arrival_time_s=now_s)
                            )
                    else:
                        raw_text = incoming.get("text")
                        if raw_text is None:
                            continue
                        else:
                            pass
                        parsed_message = json.loads(raw_text)
                        if not isinstance(parsed_message, Mapping):
                            raise ValueError("Client JSON message must be an object")
                        else:
                            pass
                        message_type = parsed_message.get("type")
                        if message_type == "input.text":
                            insert_message = parse_insert_message(parsed_message)
                            insert_chunk = TimedChunk(
                                modality="text",
                                t_start_ms=float(audio_frame_index * FRAME_DURATION_MS),
                                duration_ms=0.0,
                                seq=next_input_seq,
                                payload={
                                    "role": insert_message.role,
                                    "text": insert_message.text,
                                    "spoken": insert_message.spoken,
                                },
                                format=AMPHIONLIVE_INSERT_FORMAT,
                                eos=False,
                            )
                            next_input_seq += 1
                            enqueue_item(
                                QueuedInputItem(
                                    chunk=insert_chunk,
                                    arrival_time_s=time.monotonic(),
                                )
                            )
                        elif message_type == "session.end":
                            now_s = time.monotonic()
                            if len(pcm_buffer) % PCM16_BYTES_PER_SAMPLE != 0:
                                raise ValueError(
                                    "Trailing incomplete PCM16 sample at session.end"
                                )
                            elif pcm_buffer:
                                padded_bytes = bytes(pcm_buffer) + bytes(
                                    FRAME_BYTES - len(pcm_buffer)
                                )
                                pcm_buffer.clear()
                                tail_duration_ms = float(FRAME_DURATION_MS)
                            else:
                                padded_bytes = b""
                                tail_duration_ms = 0.0
                            eos_chunk = TimedChunk(
                                modality="audio",
                                t_start_ms=float(audio_frame_index * FRAME_DURATION_MS),
                                duration_ms=tail_duration_ms,
                                seq=next_input_seq,
                                payload=padded_bytes,
                                format="pcm16",
                                eos=True,
                            )
                            next_input_seq += 1
                            enqueue_item(
                                QueuedInputItem(chunk=eos_chunk, arrival_time_s=now_s)
                            )
                            break
                        else:
                            raise ValueError(
                                f"Unsupported client message type {message_type!r}"
                            )
            finally:
                input_closed = True
                input_wake.set()

        async def read_coordinator_outputs() -> None:
            try:
                async for output_chunk in self.client.session_outputs(session_identity):
                    if output_chunk.kind == "input_done":
                        completion = active_unit_done.pop(output_chunk.input_seq, None)
                        if completion is not None and not completion.done():
                            completion.set_result(None)
                        else:
                            pass
                    else:
                        frame_output = parse_amphionlive_output_chunk(output_chunk)
                        session_state.talker_feedback.observe(frame_output)
                        for wire_message in build_wire_messages_for_frame(
                            frame_output, session_state
                        ):
                            if isinstance(wire_message, bytes):
                                if is_websocket_connected(websocket):
                                    await websocket.send_bytes(wire_message)
                                else:
                                    pass
                            else:
                                await self.send_json(websocket, wire_message)
                if not is_closing:
                    raise RuntimeError("session output stream closed unexpectedly")
                else:
                    pass
            except Exception as exc:
                reader_error.append(exc)
                for completion in list(active_unit_done.values()):
                    if not completion.done():
                        completion.set_exception(exc)
                    else:
                        pass
                raise

        async def dispatch_queued_chunks() -> None:
            loop = asyncio.get_running_loop()
            while True:
                while not pending_items and not input_closed:
                    input_wake.clear()
                    await input_wake.wait()
                if not pending_items:
                    break
                else:
                    pass
                queued_item = pending_items.popleft()
                if reader_error:
                    raise reader_error[0]
                else:
                    pass
                should_coalesce = (
                    queued_item.chunk.modality == "audio"
                    and not queued_item.chunk.eos
                    and bool(queued_item.chunk.payload)
                )
                joined_wave = False
                if should_coalesce:
                    joined_wave = await self.wave_coalescer.enter_wave(
                        session_state.session_id
                    )
                else:
                    pass
                try:
                    dispatch_time_s = time.monotonic()
                    input_lag_ms = max(
                        0.0, (dispatch_time_s - queued_item.arrival_time_s) * 1000.0
                    )
                    completion: asyncio.Future[None] = loop.create_future()
                    active_unit_done[queued_item.chunk.seq] = completion
                    try:
                        await sync_talker_speaking_to_thinker(
                            self.client,
                            session_identity,
                            session_state.talker_feedback,
                        )
                        await self.client.append_session(
                            session_identity, queued_item.chunk
                        )
                        await asyncio.wait_for(
                            completion, timeout=SESSION_DRAIN_TIMEOUT_S
                        )
                    finally:
                        active_unit_done.pop(queued_item.chunk.seq, None)
                    frame_ms = (time.monotonic() - dispatch_time_s) * 1000.0
                finally:
                    if joined_wave:
                        self.wave_coalescer.leave_wave()
                    else:
                        pass

                if queued_item.chunk.modality == "audio" and queued_item.chunk.payload:
                    session_state.frame_count += 1
                    session_state.frame_latencies_ms.append(frame_ms)
                    session_state.input_lags_ms.append(input_lag_ms)
                    self.recent_frame_latencies_ms.append(frame_ms)
                    self.recent_input_lags_ms.append(input_lag_ms)
                    if session_state.frame_count % STATS_INTERVAL_FRAMES == 0:
                        await self.send_json(
                            websocket,
                            {
                                "type": "stats",
                                "frame": session_state.frame_count,
                                "backlog_frames": len(pending_items),
                                "input_lag_ms": round(input_lag_ms, 2),
                                "input_lag_ms_p50": percentile_ms(
                                    session_state.input_lags_ms, 0.50
                                ),
                                "frame_ms_p50": round(
                                    statistics.median(session_state.frame_latencies_ms),
                                    2,
                                ),
                                "frame_ms_p95": percentile_ms(
                                    session_state.frame_latencies_ms, 0.95
                                ),
                                "frame_ms_max": round(
                                    max(session_state.frame_latencies_ms), 2
                                ),
                            },
                        )
                    else:
                        pass
                else:
                    pass

        self.wave_coalescer.register_session(session_state.session_id)
        receiver_task = asyncio.create_task(receive_client_frames())
        reader_task = asyncio.create_task(read_coordinator_outputs())
        dispatcher_task = asyncio.create_task(dispatch_queued_chunks())
        try:
            done, _ = await asyncio.wait(
                {receiver_task, dispatcher_task, reader_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if dispatcher_task in done:
                dispatcher_task.result()
            else:
                pass
            if reader_task in done:
                reader_task.result()
            else:
                pass
            if receiver_task in done:
                receiver_task.result()
                if not client_disconnected and not dispatcher_task.done():
                    drain_done, _ = await asyncio.wait(
                        {dispatcher_task, reader_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if dispatcher_task in drain_done:
                        dispatcher_task.result()
                    else:
                        pass
                    if reader_task in drain_done:
                        reader_task.result()
                    else:
                        pass
                else:
                    pass
            else:
                pass
        finally:
            is_closing = True
            self.wave_coalescer.unregister_session(session_state.session_id)
            for task in (receiver_task, dispatcher_task, reader_task):
                if not task.done():
                    task.cancel()
                else:
                    pass
            await asyncio.gather(
                receiver_task, dispatcher_task, reader_task, return_exceptions=True
            )


def mount_amphion_ws(
    app: FastAPI,
    *,
    client: Client,
    pipeline_config: AmphionLivePipelineConfig,
    path: str = "/ws/amphionlive",
    session_limits: SessionLimits | None = None,
    include_health_routes: bool = True,
) -> AmphionLiveWebSocketAdapter:
    """Mount the AmphionLive WebSocket compatibility routes onto a FastAPI app."""
    adapter = AmphionLiveWebSocketAdapter(
        client, pipeline_config, session_limits=session_limits
    )

    @app.websocket(path)
    async def amphionlive_ws_endpoint(websocket: WebSocket) -> None:
        await adapter.handle_websocket(websocket)

    if include_health_routes:

        @app.get("/healthz")
        async def amphionlive_healthz() -> dict[str, JsonValue]:
            return adapter.healthz_payload()

        @app.get("/status")
        async def amphionlive_status() -> dict[str, JsonValue]:
            return adapter.status_payload()

    else:
        pass
    return adapter


def create_amphion_ws_app(
    *,
    client: Client,
    pipeline_config: AmphionLivePipelineConfig,
    session_limits: SessionLimits | None = None,
) -> FastAPI:
    """Create a standalone FastAPI app serving AmphionLive WS on / and /ws/amphionlive."""
    app = FastAPI(title="amphionlive-ws")
    adapter = mount_amphion_ws(
        app,
        client=client,
        pipeline_config=pipeline_config,
        path="/",
        session_limits=session_limits,
        include_health_routes=True,
    )

    @app.websocket("/ws/amphionlive")
    async def amphionlive_ws_alias(websocket: WebSocket) -> None:
        await adapter.handle_websocket(websocket)

    app.state.amphion_ws_adapter = adapter
    return app


__all__ = [
    "AmphionLiveInsertMessage",
    "AmphionLiveSessionState",
    "AmphionLiveStartMessage",
    "AmphionLiveWebSocketAdapter",
    "FRAME_BYTES",
    "STATS_INTERVAL_FRAMES",
    "build_wire_messages_for_frame",
    "create_amphion_ws_app",
    "mount_amphion_ws",
    "parse_insert_message",
    "parse_start_message",
]
