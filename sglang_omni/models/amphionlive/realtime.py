# SPDX-License-Identifier: Apache-2.0
"""Native OpenAI realtime deployment and shared frame output decoding for AmphionLive-1.0."""

from __future__ import annotations

import asyncio
import io
import json
import wave
from collections.abc import AsyncIterator, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from pydantic import JsonValue

from sglang_omni.client.client import Client
from sglang_omni.config.schema import PipelineConfig
from sglang_omni.models.amphionlive.config import (
    THINKER_STAGE,
    AmphionLivePipelineConfig,
)
from sglang_omni.models.amphionlive.spec import (
    AMPHIONLIVE_INSERT_FORMAT,
    FRAME_DURATION_MS,
    INPUT_SAMPLE_RATE_HZ,
    OUTPUT_SAMPLE_RATE_HZ,
    PCM16_BYTES_PER_SAMPLE,
)
from sglang_omni.models.amphionlive.talker_utils import (
    VOICE_FILENAME_SUFFIXES,
    decode_voice_clone_pcm16,
    waveform_to_pcm16_bytes,
)
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import (
    OutputChunk,
    SessionIdentity,
    SessionLimits,
    TimedChunk,
)
from sglang_omni.proto.streams import CONTROL, SESSION_CONTROL
from sglang_omni.serve.realtime.adapters import CoordinatorAdapter
from sglang_omni.serve.realtime.manager import (
    RealtimeDeployment,
    runtime_limits_for_pipeline,
)
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    AudioFinished,
    FunctionCallFinished,
    OutputEvent,
    ResponseFinished,
    ResponseStarted,
    ResponseStatus,
    TextDelta,
    TextFinished,
)
from sglang_omni.serve.realtime.schema import SessionConfiguration
from sglang_omni.serve.realtime.types import (
    Capabilities,
    ProtocolError,
    RuntimeLimits,
    Unit,
    samples_to_ms,
)

MAX_CALL_OUTPUT_CHARS = 3000
REFERENCE_AUDIO_WORKERS = ThreadPoolExecutor(
    max_workers=2, thread_name_prefix="reference-audio"
)
TALKER_SPEAKING_CONTROL_TYPE = "amphionlive.talker_speaking"
AMPHIONLIVE_MAX_OUTPUT_CHUNKS = 1024
AMPHIONLIVE_MAX_OUTPUT_BYTES = 32 * 1024 * 1024
NATIVE_TERMINAL_COMPLETED: tuple[ResponseStatus, str] = ("completed", "stop")
NATIVE_TERMINAL_CUT: tuple[ResponseStatus, str] = ("incomplete", "max_output_tokens")


def native_terminal_for_reason(raw_reason: str | None) -> tuple[ResponseStatus, str]:
    """Map an AmphionLive internal reply done reason to a native realtime terminal."""
    if raw_reason in ("yield", "max_patches", "eos_drain_timeout"):
        return NATIVE_TERMINAL_CUT
    else:
        return NATIVE_TERMINAL_COMPLETED


@dataclass(frozen=True, kw_only=True)
class AmphionLiveToolCall:
    """One structured tool call emitted by the Thinker."""

    name: str | None
    arguments: dict[str, str]
    text: str


@dataclass(frozen=True, kw_only=True)
class AmphionLiveFrameOutput:
    """Validated per-frame terminal payload emitted by Stage 2 Talker."""

    frame_index: int
    reply_id: int | None
    reply_started: bool
    reply_forced: bool
    text_delta: str
    reply_text: str
    reply_finished: bool
    reply_done_reason: str | None
    previous_reply_finished: bool
    previous_reply_id: int | None
    previous_reply_text: str
    previous_reply_done_reason: str | None
    yield_fired: bool
    yield_prob: float
    tool_calls: tuple[AmphionLiveToolCall, ...]
    pcm_patches: tuple[bytes, ...]
    output_sample_rate_hz: int
    micro_timings: dict[str, float]
    talker_speaking: bool = False


def parse_bool_field(
    payload: Mapping[str, object],
    field_name: str,
    *,
    default: bool,
) -> bool:
    raw_value = payload.get(field_name)
    if raw_value is None:
        return default
    elif isinstance(raw_value, bool):
        return raw_value
    else:
        raise ValueError(f"Expected boolean for {field_name}")


def parse_optional_int_field(
    payload: Mapping[str, object],
    field_name: str,
) -> int | None:
    raw_value = payload.get(field_name)
    if raw_value is None:
        return None
    elif isinstance(raw_value, int) and not isinstance(raw_value, bool):
        return raw_value
    else:
        raise ValueError(f"Expected integer or None for {field_name}")


def parse_int_field(
    payload: Mapping[str, object],
    field_name: str,
    *,
    default: int,
) -> int:
    parsed_value = parse_optional_int_field(payload, field_name)
    if parsed_value is None:
        return default
    else:
        return parsed_value


def parse_float_field(
    payload: Mapping[str, object],
    field_name: str,
    *,
    default: float,
) -> float:
    raw_value = payload.get(field_name)
    if raw_value is None:
        return default
    elif isinstance(raw_value, (int, float)) and not isinstance(raw_value, bool):
        return float(raw_value)
    else:
        raise ValueError(f"Expected float for {field_name}")


def parse_optional_str_field(
    payload: Mapping[str, object],
    field_name: str,
) -> str | None:
    raw_value = payload.get(field_name)
    if raw_value is None:
        return None
    elif isinstance(raw_value, str):
        return raw_value
    else:
        raise ValueError(f"Expected string or None for {field_name}")


def parse_str_field(
    payload: Mapping[str, object],
    field_name: str,
    *,
    default: str,
) -> str:
    parsed_value = parse_optional_str_field(payload, field_name)
    if parsed_value is None:
        return default
    else:
        return parsed_value


def parse_tool_calls(raw_tool_calls: object) -> tuple[AmphionLiveToolCall, ...]:
    if raw_tool_calls is None:
        return ()
    elif not isinstance(raw_tool_calls, list):
        raise ValueError("Expected list for tool_calls")
    else:
        pass
    parsed_calls: list[AmphionLiveToolCall] = []
    for raw_call in raw_tool_calls:
        if not isinstance(raw_call, Mapping):
            raise ValueError("Each tool_calls entry must be a mapping")
        else:
            pass
        call_name = parse_optional_str_field(raw_call, "name")
        call_text = parse_str_field(raw_call, "text", default="")
        raw_arguments = raw_call.get("arguments")
        parsed_arguments: dict[str, str] = {}
        if raw_arguments is None:
            pass
        elif isinstance(raw_arguments, Mapping):
            for argument_name, argument_value in raw_arguments.items():
                if not isinstance(argument_name, str):
                    raise ValueError("Tool call argument names must be strings")
                else:
                    parsed_arguments[argument_name] = str(argument_value)
        else:
            raise ValueError("Tool call arguments must be a mapping")
        parsed_calls.append(
            AmphionLiveToolCall(
                name=call_name,
                arguments=parsed_arguments,
                text=call_text,
            )
        )
    return tuple(parsed_calls)


def parse_pcm_patches(payload: Mapping[str, object]) -> tuple[bytes, ...]:
    raw_patches = payload.get("pcm_patches")
    patches: list[bytes] = []
    if raw_patches is not None:
        if not isinstance(raw_patches, list):
            raise ValueError("Expected list of bytes for pcm_patches")
        else:
            pass
        for patch_bytes in raw_patches:
            if not isinstance(patch_bytes, bytes):
                raise ValueError("Each pcm_patches entry must be bytes")
            elif len(patch_bytes) % PCM16_BYTES_PER_SAMPLE != 0:
                raise ValueError("PCM16 audio patch must have even byte length")
            elif patch_bytes:
                patches.append(patch_bytes)
            else:
                pass
    else:
        raw_pcm = payload.get("pcm")
        if raw_pcm is None:
            pass
        elif not isinstance(raw_pcm, bytes):
            raise ValueError("Expected bytes for pcm")
        elif len(raw_pcm) % PCM16_BYTES_PER_SAMPLE != 0:
            raise ValueError("PCM16 audio chunk must have even byte length")
        elif raw_pcm:
            patches.append(raw_pcm)
        else:
            pass
    return tuple(patches)


def parse_micro_timings(raw_timings: object) -> dict[str, float]:
    if raw_timings is None:
        return {}
    elif not isinstance(raw_timings, Mapping):
        raise ValueError("Expected mapping for micro_timings")
    else:
        pass
    timings: dict[str, float] = {}
    for metric_name, metric_value in raw_timings.items():
        if not isinstance(metric_name, str):
            raise ValueError("micro_timings keys must be strings")
        elif isinstance(metric_value, (int, float)) and not isinstance(
            metric_value, bool
        ):
            timings[metric_name] = float(metric_value)
        else:
            raise ValueError(f"micro_timings[{metric_name}] must be numeric")
    return timings


def parse_amphionlive_output_chunk(
    output_chunk: OutputChunk,
) -> AmphionLiveFrameOutput:
    """Validate and decode a terminal OutputChunk into AmphionLiveFrameOutput."""
    raw_payload = output_chunk.payload
    if not isinstance(raw_payload, Mapping):
        raise ValueError("AmphionLive terminal payload must be a mapping")
    else:
        pass
    text_delta = parse_str_field(raw_payload, "text_delta", default="")
    if not text_delta:
        text_delta = parse_str_field(raw_payload, "reply_text_delta", default="")
    else:
        pass
    if not text_delta:
        text_delta = parse_str_field(raw_payload, "text", default="")
    else:
        pass
    return AmphionLiveFrameOutput(
        frame_index=parse_int_field(
            raw_payload, "frame_index", default=output_chunk.input_seq
        ),
        reply_id=parse_optional_int_field(raw_payload, "reply_id"),
        reply_started=parse_bool_field(raw_payload, "reply_started", default=False),
        reply_forced=parse_bool_field(raw_payload, "reply_forced", default=False),
        text_delta=text_delta,
        reply_text=parse_str_field(raw_payload, "reply_text", default=""),
        reply_finished=parse_bool_field(raw_payload, "reply_finished", default=False),
        reply_done_reason=parse_optional_str_field(raw_payload, "reply_done_reason"),
        previous_reply_finished=parse_bool_field(
            raw_payload, "previous_reply_finished", default=False
        ),
        previous_reply_id=parse_optional_int_field(raw_payload, "previous_reply_id"),
        previous_reply_text=parse_str_field(
            raw_payload, "previous_reply_text", default=""
        ),
        previous_reply_done_reason=parse_optional_str_field(
            raw_payload, "previous_reply_done_reason"
        ),
        yield_fired=parse_bool_field(raw_payload, "yield_fired", default=False),
        yield_prob=parse_float_field(raw_payload, "yield_prob", default=0.0),
        tool_calls=parse_tool_calls(raw_payload.get("tool_calls")),
        pcm_patches=parse_pcm_patches(raw_payload),
        output_sample_rate_hz=parse_int_field(
            raw_payload, "output_sample_rate_hz", default=OUTPUT_SAMPLE_RATE_HZ
        ),
        micro_timings=parse_micro_timings(raw_payload.get("micro_timings")),
        talker_speaking=parse_bool_field(raw_payload, "talker_speaking", default=False),
    )


def strip_voice_suffix(stem: str) -> str:
    for suffix in VOICE_FILENAME_SUFFIXES:
        if stem.endswith(suffix):
            return stem.removesuffix(suffix)
        else:
            pass
    return stem


def discover_packaged_voices(model_path: str) -> tuple[str, ...]:
    """Return canonical voice names discovered under model_path/voices."""
    voices_directory = Path(model_path).expanduser() / "voices"
    if not voices_directory.is_dir():
        return ()
    else:
        pass
    discovered = sorted(
        {
            strip_voice_suffix(voice_file.stem)
            for voice_file in voices_directory.glob("*.wav")
            if voice_file.stem
        }
    )
    return tuple(discovered)


def decode_reference_wav_to_pcm16(
    wav_bytes: bytes,
    *,
    target_sample_rate_hz: int = INPUT_SAMPLE_RATE_HZ,
) -> bytes:
    """Decode validated PCM16 WAV bytes into 16 kHz mono little-endian PCM16 bytes."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as reader:
        sample_rate_hz = reader.getframerate()
        channel_count = reader.getnchannels()
        sample_width = reader.getsampwidth()
        frame_count = reader.getnframes()
        raw_pcm = reader.readframes(frame_count)
    if sample_width != PCM16_BYTES_PER_SAMPLE:
        raise ValueError(
            f"Expected 16-bit PCM WAV reference audio, got sample width {sample_width}"
        )
    else:
        pass
    samples = np.frombuffer(raw_pcm, dtype="<i2").astype(np.float32) / 32768.0
    if channel_count > 1:
        samples = samples.reshape(-1, channel_count).mean(axis=1)
    else:
        pass
    return waveform_to_pcm16_bytes(
        torch.from_numpy(samples),
        source_sample_rate_hz=sample_rate_hz,
        target_sample_rate_hz=target_sample_rate_hz,
    )


def build_session_request(
    pipeline_config: AmphionLivePipelineConfig,
    session_config: SessionConfiguration,
) -> OmniRequest:
    """Translate a realtime SessionConfiguration into an AmphionLive open request."""
    extension = session_config.get("sglang", {})
    selected_voice = extension.get("voice") or pipeline_config.default_voice
    reference_field = (
        "tts_reference_audio"
        if extension.get("tts_reference_audio")
        else "reference_audio"
    )
    reference_audio = extension.get(reference_field)
    if reference_audio is None:
        voice_sample_pcm16 = None
    else:
        try:
            voice_sample_pcm16 = decode_reference_wav_to_pcm16(reference_audio.data)
            decode_voice_clone_pcm16(voice_sample_pcm16)
        except (ValueError, wave.Error, EOFError) as exc:
            raise ProtocolError(
                "invalid_request", str(exc), f"session.sglang.{reference_field}"
            ) from exc
    params: dict[str, JsonValue | bytes] = {
        "mode": pipeline_config.default_mode,
        "prompt_language": pipeline_config.default_prompt_language,
        "instructions": session_config.get("instructions"),
        "base_prompt": True,
        "memories": [],
        "without_tools": [],
        "voice": "clone" if voice_sample_pcm16 is not None else selected_voice,
        "voice_sample_pcm16": voice_sample_pcm16,
        "decode": pipeline_config.decode.to_override_dict(),
        "idle_pause": pipeline_config.idle_pause,
    }
    return OmniRequest(inputs=None, params=params)


class AmphionLiveOutputConverter:
    """Convert AmphionLive per-frame OutputChunks into typed realtime OutputEvents."""

    def __init__(self) -> None:
        self.session_identity: SessionIdentity | None = None
        self.response_id: str | None = None
        self.item_id: str | None = None
        self.transcript: str = ""
        self.has_audio: bool = False
        self.response_serial: int = 0
        self.response_call_count: int = 0
        self.unanswered_call_ids: set[str] = set()
        self.tool_output_rejected = False

    def open_response(
        self,
        session_identity: SessionIdentity,
        reply_id: int | None,
    ) -> list[OutputEvent]:
        self.response_call_count = 0
        if reply_id is not None:
            response_suffix = f"r{reply_id}"
        else:
            response_suffix = f"s{self.response_serial}"
        self.response_serial += 1
        self.response_id = (
            f"{session_identity.id}-o{session_identity.open_index}-{response_suffix}"
        )
        self.item_id = f"{self.response_id}-item"
        self.transcript = ""
        self.has_audio = False
        return [ResponseStarted(self.response_id)]

    def close_response(
        self,
        *,
        status: ResponseStatus,
        reason: str,
        final_text: str = "",
    ) -> list[OutputEvent]:
        if self.response_id is None or self.item_id is None:
            return []
        else:
            pass
        resolved_text = final_text if final_text else self.transcript
        events: list[OutputEvent] = [
            TextFinished(self.response_id, self.item_id, resolved_text)
        ]
        if self.has_audio:
            events.append(AudioFinished(self.response_id, self.item_id))
        else:
            pass
        events.append(
            ResponseFinished(
                response_id=self.response_id,
                item_id=self.item_id,
                text=resolved_text,
                has_audio=self.has_audio,
                status=status,
                reason=reason,
            )
        )
        self.response_id = None
        self.item_id = None
        self.transcript = ""
        self.has_audio = False
        return events

    def emit_tool_call_events(
        self,
        session_identity: SessionIdentity,
        tool_call: AmphionLiveToolCall,
    ) -> list[OutputEvent]:
        if not tool_call.name:
            raise ValueError("A function call requires a name")
        else:
            pass
        standalone = self.response_id is None
        events = self.open_response(session_identity, None) if standalone else []
        assert self.response_id is not None
        self.response_call_count += 1
        call_id = f"{self.response_id}-call-{self.response_call_count}"
        self.unanswered_call_ids.add(call_id)
        events.append(
            FunctionCallFinished(
                response_id=self.response_id,
                item_id=f"{call_id}-item",
                output_index=self.response_call_count,
                call_id=call_id,
                name=tool_call.name,
                arguments=json.dumps(tool_call.arguments, ensure_ascii=False),
            )
        )
        if standalone:
            events.extend(self.close_response(status="completed", reason="tool_call"))
        else:
            pass
        return events

    def __call__(self, output_chunk: OutputChunk) -> Iterable[OutputEvent]:
        if isinstance(output_chunk.payload, Mapping) and output_chunk.payload.get(
            "tool_output_rejected"
        ):
            self.tool_output_rejected = True
            return []
        else:
            pass
        frame_output = parse_amphionlive_output_chunk(output_chunk)
        session_identity = output_chunk.session_identity
        if (
            self.session_identity is not None
            and self.session_identity != session_identity
        ):
            self.unanswered_call_ids.clear()
            self.response_id = None
            self.item_id = None
            self.transcript = ""
            self.has_audio = False
        else:
            pass
        self.session_identity = session_identity
        events: list[OutputEvent] = []

        if frame_output.previous_reply_finished and self.response_id is not None:
            previous_status, previous_reason = native_terminal_for_reason(
                frame_output.previous_reply_done_reason
            )
            events.extend(
                self.close_response(
                    status=previous_status,
                    reason=previous_reason,
                    final_text=frame_output.previous_reply_text,
                )
            )
        else:
            pass

        if frame_output.reply_started:
            if self.response_id is not None:
                close_status, close_reason = NATIVE_TERMINAL_COMPLETED
                events.extend(
                    self.close_response(
                        status=close_status,
                        reason=close_reason,
                    )
                )
            else:
                pass
            events.extend(self.open_response(session_identity, frame_output.reply_id))
        else:
            pass

        if frame_output.text_delta or frame_output.pcm_patches:
            if self.response_id is None:
                events.extend(
                    self.open_response(session_identity, frame_output.reply_id)
                )
            else:
                pass
            assert self.response_id is not None and self.item_id is not None
            if frame_output.text_delta:
                self.transcript += frame_output.text_delta
                events.append(
                    TextDelta(self.response_id, self.item_id, frame_output.text_delta)
                )
            else:
                pass
            for patch_bytes in frame_output.pcm_patches:
                self.has_audio = True
                events.append(AudioDelta(self.response_id, self.item_id, patch_bytes))
        else:
            pass

        for tool_call in frame_output.tool_calls:
            events.extend(self.emit_tool_call_events(session_identity, tool_call))

        if frame_output.yield_fired and self.response_id is not None:
            cut_status, cut_reason = NATIVE_TERMINAL_CUT
            events.extend(
                self.close_response(
                    status=cut_status,
                    reason=cut_reason,
                    final_text=frame_output.reply_text,
                )
            )
        elif frame_output.reply_finished and self.response_id is not None:
            done_status, done_reason = native_terminal_for_reason(
                frame_output.reply_done_reason
            )
            events.extend(
                self.close_response(
                    status=done_status,
                    reason=done_reason,
                    final_text=frame_output.reply_text,
                )
            )
        else:
            pass

        if output_chunk.eos and self.response_id is not None:
            eos_status, eos_reason = native_terminal_for_reason(
                frame_output.reply_done_reason
            )
            events.extend(
                self.close_response(
                    status=eos_status,
                    reason=eos_reason,
                    final_text=frame_output.reply_text,
                )
            )
        else:
            pass
        return events


@dataclass(kw_only=True)
class TalkerSpeakingFeedbackState:
    """Track Stage 2 talker speaking state and emit Stage 1 control updates on transitions."""

    observed_speaking: bool = False
    observed_reply_id: int | None = None
    observed_frame_index: int = 0
    synced_speaking: bool = False
    synced_reply_id: int | None = None
    control_seq: int = 0

    def observe(self, payload: Mapping[str, object], input_sequence: int) -> None:
        self.observed_speaking = parse_bool_field(
            payload, "talker_speaking", default=False
        )
        self.observed_reply_id = parse_optional_int_field(payload, "reply_id")
        self.observed_frame_index = max(
            self.observed_frame_index,
            parse_int_field(payload, "frame_index", default=input_sequence),
        )

    def build_pending_control_chunk(self) -> tuple[TimedChunk, bool, int | None] | None:
        speaking_changed = self.observed_speaking != self.synced_speaking
        reply_changed = (
            self.observed_speaking and self.observed_reply_id != self.synced_reply_id
        )
        if not speaking_changed and not reply_changed:
            return None
        else:
            pass
        chunk = TimedChunk(
            modality=CONTROL,
            t_start_ms=float(self.observed_frame_index * FRAME_DURATION_MS),
            duration_ms=0.0,
            seq=self.control_seq,
            payload={
                "type": TALKER_SPEAKING_CONTROL_TYPE,
                "talker_speaking": self.observed_speaking,
                "reply_id": self.observed_reply_id,
            },
            format=SESSION_CONTROL,
            eos=False,
        )
        self.control_seq += 1
        return chunk, self.observed_speaking, self.observed_reply_id

    def mark_synced(self, speaking: bool, reply_id: int | None) -> None:
        self.synced_speaking = speaking
        self.synced_reply_id = reply_id


async def sync_talker_speaking_to_thinker(
    client: Client,
    session_identity: SessionIdentity,
    feedback_state: TalkerSpeakingFeedbackState,
) -> None:
    """Forward Stage 2 talker speaking transitions to Stage 1 Thinker before the next frame."""
    pending_control = feedback_state.build_pending_control_chunk()
    if pending_control is None:
        return
    else:
        pass
    control_chunk, speaking, reply_id = pending_control
    await client.control_session(
        session_identity,
        control_chunk,
        stages=[THINKER_STAGE],
        should_preempt=False,
    )
    feedback_state.mark_synced(speaking, reply_id)


class AmphionLiveControlProxyClient:
    """Proxy Client for CoordinatorAdapter that relays Stage 2 talker_speaking to Stage 1."""

    def __init__(self, client: Client) -> None:
        self.client = client
        self.feedback_by_session: dict[SessionIdentity, TalkerSpeakingFeedbackState] = (
            {}
        )

    async def open_session(
        self,
        request: OmniRequest,
        *,
        limits: SessionLimits | None = None,
        session_id: str | None = None,
    ) -> SessionIdentity:
        session_identity = await self.client.open_session(
            request, limits=limits, session_id=session_id
        )
        self.feedback_by_session[session_identity] = TalkerSpeakingFeedbackState()
        return session_identity

    async def append_session(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        *,
        ready_timestamp_ns: int | None = None,
        ready_run_id: str | None = None,
    ) -> int:
        feedback_state = self.feedback_by_session.get(session_identity)
        if feedback_state is not None:
            await sync_talker_speaking_to_thinker(
                self.client, session_identity, feedback_state
            )
        else:
            pass
        return await self.client.append_session(
            session_identity,
            chunk,
            ready_timestamp_ns=ready_timestamp_ns,
            ready_run_id=ready_run_id,
        )

    async def session_outputs(
        self, session_identity: SessionIdentity
    ) -> AsyncIterator[OutputChunk]:
        feedback_state = self.feedback_by_session.get(session_identity)
        async for output_chunk in self.client.session_outputs(session_identity):
            if (
                feedback_state is not None
                and output_chunk.kind != "input_done"
                and isinstance(output_chunk.payload, Mapping)
                and not output_chunk.payload.get("tool_output_rejected")
            ):
                feedback_state.observe(output_chunk.payload, output_chunk.input_seq)
            else:
                pass
            yield output_chunk

    async def control_session(
        self,
        session_identity: SessionIdentity,
        event: TimedChunk,
        *,
        stages: list[str] | None = None,
        should_preempt: bool = False,
    ) -> None:
        await self.client.control_session(
            session_identity,
            event,
            stages=stages,
            should_preempt=should_preempt,
        )

    async def close_session(self, session_identity: SessionIdentity) -> None:
        self.feedback_by_session.pop(session_identity, None)
        await self.client.close_session(session_identity)

    def health(self) -> dict[str, JsonValue]:
        return self.client.health()


class AmphionLiveRealtimeAdapter(CoordinatorAdapter):
    """Interleave audio and tool results in one contiguous pipeline sequence."""

    output_converter: AmphionLiveOutputConverter

    def __init__(
        self,
        client: AmphionLiveControlProxyClient,
        pipeline_config: AmphionLivePipelineConfig,
        limits: SessionLimits,
    ) -> None:
        super().__init__(
            client,
            request_builder=lambda session_config: build_session_request(
                pipeline_config, session_config
            ),
            output_converter=AmphionLiveOutputConverter(),
            input_sample_rate_hz=INPUT_SAMPLE_RATE_HZ,
            atomic_consumption=True,
            stream_eos_outputs=True,
            limits=limits,
        )
        self.input_lock: asyncio.Lock = asyncio.Lock()
        self.next_input_sequence: int = 0
        self.audio_end_ms: float = 0.0
        self.input_ended: bool = False

    async def build_open_request(self, config: SessionConfiguration) -> OmniRequest:
        extension = config.get("sglang", {})
        if extension.get("tts_reference_audio") or extension.get("reference_audio"):
            return await asyncio.get_running_loop().run_in_executor(
                REFERENCE_AUDIO_WORKERS, self.request_builder, config
            )
        else:
            return self.request_builder(config)

    async def process(self, unit: Unit) -> int:
        async with self.input_lock:
            consumed = await super().process(
                replace(unit, input_sequence=self.next_input_sequence)
            )
            self.next_input_sequence += 1
            self.audio_end_ms = samples_to_ms(
                unit.start_sample + consumed, INPUT_SAMPLE_RATE_HZ
            )
            self.input_ended = unit.eos
            return consumed

    async def answer_call(self, call_id: str, output: str) -> None:
        assert self.session_identity is not None
        async with self.input_lock:
            if self.input_ended:
                raise ProtocolError("invalid_request", "session input has ended")
            elif call_id not in self.output_converter.unanswered_call_ids:
                raise ProtocolError(
                    "invalid_request",
                    "call_id names no function call awaiting output",
                    "item.call_id",
                )
            elif not output.strip():
                raise ProtocolError(
                    "invalid_request", "function call output is blank", "item.output"
                )
            elif len(output) > MAX_CALL_OUTPUT_CHARS:
                raise ProtocolError(
                    "invalid_request",
                    f"function call output exceeds {MAX_CALL_OUTPUT_CHARS} characters",
                    "item.output",
                )
            else:
                self.output_converter.tool_output_rejected = False
                await self.process_chunk(
                    TimedChunk(
                        modality="text",
                        t_start_ms=self.audio_end_ms,
                        duration_ms=0.0,
                        seq=self.next_input_sequence,
                        payload={"role": "tool", "text": output, "spoken": None},
                        format=AMPHIONLIVE_INSERT_FORMAT,
                    ),
                )
                self.next_input_sequence += 1
                if self.output_converter.tool_output_rejected:
                    raise ProtocolError(
                        "invalid_request",
                        "function call output exceeds remaining context",
                        "item.output",
                    )
                else:
                    self.output_converter.unanswered_call_ids.remove(call_id)


def create_realtime_deployment(
    client: Client,
    pipeline_config: PipelineConfig | None = None,
    *,
    session_limits: SessionLimits | None = None,
) -> RealtimeDeployment:
    """Build the native 80 ms full-duplex RealtimeDeployment for AmphionLive-1.0."""
    if not isinstance(pipeline_config, AmphionLivePipelineConfig):
        raise TypeError(
            "create_realtime_deployment requires an AmphionLivePipelineConfig"
        )
    else:
        pass
    resolved_limits = (
        session_limits
        if session_limits is not None
        else SessionLimits(
            max_output_chunks=AMPHIONLIVE_MAX_OUTPUT_CHUNKS,
            max_output_bytes=AMPHIONLIVE_MAX_OUTPUT_BYTES,
        )
    )
    proxy_client = AmphionLiveControlProxyClient(client)

    def create_adapter() -> AmphionLiveRealtimeAdapter:
        return AmphionLiveRealtimeAdapter(
            proxy_client, pipeline_config, resolved_limits
        )

    return RealtimeDeployment(
        capabilities=Capabilities(
            interaction="native",
            input_sample_rate_hz=INPUT_SAMPLE_RATE_HZ,
            output_sample_rate_hz=pipeline_config.output_sample_rate_hz,
            output_modalities=("audio", "text"),
            native_unit_ms=FRAME_DURATION_MS,
            tail_policy="pad",
            separate_audio_eos=True,
            ordered_tool_inputs=True,
            supports_reference_audio=True,
            voices=discover_packaged_voices(pipeline_config.model_path),
        ),
        adapter_factory=create_adapter,
        limits=runtime_limits_for_pipeline(
            pipeline_config,
            RuntimeLimits(cleanup_timeout_s=resolved_limits.operation_timeout_s),
        ),
        session_limits=resolved_limits,
        max_connections=pipeline_config.max_sessions,
    )


__all__ = [
    "AMPHIONLIVE_MAX_OUTPUT_BYTES",
    "AMPHIONLIVE_MAX_OUTPUT_CHUNKS",
    "AmphionLiveControlProxyClient",
    "AmphionLiveFrameOutput",
    "AmphionLiveOutputConverter",
    "AmphionLiveRealtimeAdapter",
    "AmphionLiveToolCall",
    "NATIVE_TERMINAL_COMPLETED",
    "NATIVE_TERMINAL_CUT",
    "TALKER_SPEAKING_CONTROL_TYPE",
    "TalkerSpeakingFeedbackState",
    "build_session_request",
    "create_realtime_deployment",
    "decode_reference_wav_to_pcm16",
    "discover_packaged_voices",
    "native_terminal_for_reason",
    "parse_amphionlive_output_chunk",
    "sync_talker_speaking_to_thinker",
]
