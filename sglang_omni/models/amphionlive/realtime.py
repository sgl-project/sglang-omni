# SPDX-License-Identifier: Apache-2.0
"""AmphionLive realtime deployment, session setup and input sequencing."""

from __future__ import annotations

import asyncio
import base64
import io
import wave
from collections import deque
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Protocol

import numpy as np
import soundfile as sf
import torch
from pydantic import JsonValue

from sglang_omni.client.client import Client
from sglang_omni.config.schema import PipelineConfig
from sglang_omni.models.amphionlive.config import AmphionLivePipelineConfig
from sglang_omni.models.amphionlive.frame_payloads import (
    AMPHIONLIVE_INSERT_FORMAT,
    FRAME_DURATION_MS,
    FRAME_SAMPLES,
    INPUT_SAMPLE_RATE_HZ,
    PCM16_AMPLITUDE_SCALE,
    PCM16_BYTES_PER_SAMPLE,
    InsertPayload,
    TalkerStepPayload,
)
from sglang_omni.models.amphionlive.frontend_contract import FrontendContract
from sglang_omni.models.amphionlive.prompt_layout import (
    MAX_SESSION_INSTRUCTION_CHARACTERS,
)
from sglang_omni.models.amphionlive.realtime_events import AmphionLiveOutputConverter
from sglang_omni.models.amphionlive.realtime_feedback import (
    AmphionLiveControlProxyClient,
)
from sglang_omni.models.amphionlive.spec import AmphionLiveSpec
from sglang_omni.models.amphionlive.talker_utils import (
    VOICE_FILENAME_SUFFIXES,
    decode_voice_clone_pcm16,
    resolve_voice_path,
    waveform_to_pcm16_bytes,
)
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import OutputChunk, SessionLimits, TimedChunk
from sglang_omni.serve.realtime.adapters import CoordinatorAdapter
from sglang_omni.serve.realtime.manager import (
    RealtimeDeployment,
    runtime_limits_for_pipeline,
)
from sglang_omni.serve.realtime.output import OutputEvent, TurnFailure
from sglang_omni.serve.realtime.schema import AudioReference, SessionConfiguration
from sglang_omni.serve.realtime.types import (
    Capabilities,
    ProtocolError,
    RuntimeLimits,
    Unit,
    samples_to_ms,
)

MAX_CALL_OUTPUT_CHARACTERS = 3000
AMPHIONLIVE_MAX_OUTPUT_CHUNKS = 1024
AMPHIONLIVE_MAX_OUTPUT_BYTES = 32 * 1024 * 1024
WARMUP_UNITS_PER_SESSION = 4


def strip_voice_suffix(stem: str) -> str:
    return next(
        stem.removesuffix(suffix)
        for suffix in VOICE_FILENAME_SUFFIXES
        if stem.endswith(suffix)
    )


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
    """Decode a PCM16 WAV to mono little-endian PCM16 at the target sample rate."""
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
    samples = (
        np.frombuffer(raw_pcm, dtype="<i2").astype(np.float32) / PCM16_AMPLITUDE_SCALE
    )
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
    instructions = session_config.get("instructions")
    if (
        isinstance(instructions, str)
        and len(instructions) > MAX_SESSION_INSTRUCTION_CHARACTERS
    ):
        raise ProtocolError(
            "invalid_request",
            f"instructions exceed {MAX_SESSION_INSTRUCTION_CHARACTERS} characters",
            "session.instructions",
        )
    else:
        pass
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
        voices_directory = Path(pipeline_config.model_path).expanduser() / "voices"
        try:
            voice_path = resolve_voice_path(selected_voice, voices_directory)
            reference_audio_metadata = sf.info(str(voice_path))
            if (
                reference_audio_metadata.frames <= 0
                or reference_audio_metadata.samplerate <= 0
            ):
                raise ValueError(f"Invalid reference audio {voice_path}")
            else:
                pass
        except (sf.LibsndfileError, OSError, ValueError) as exc:
            raise ProtocolError(
                "invalid_request",
                f"Voice {selected_voice!r} is unavailable. Configure packaged voices or supply session.sglang.reference_audio.",
                "session.sglang.voice",
            ) from exc
    else:
        try:
            voice_sample_pcm16 = decode_reference_wav_to_pcm16(reference_audio.data)
            decode_voice_clone_pcm16(voice_sample_pcm16)
        except (ValueError, wave.Error, EOFError) as exc:
            raise ProtocolError(
                "invalid_request", str(exc), f"session.sglang.{reference_field}"
            ) from exc
    session_parameters: dict[str, JsonValue | bytes] = {
        "mode": pipeline_config.default_mode,
        "prompt_language": pipeline_config.default_prompt_language,
        "instructions": instructions,
        "voice": "clone" if voice_sample_pcm16 is not None else selected_voice,
        "voice_sample_pcm16": voice_sample_pcm16,
        "decode": pipeline_config.decode.model_dump(mode="json", exclude_none=True),
        "idle_pause": pipeline_config.idle_pause,
    }
    return OmniRequest(inputs=None, params=session_parameters)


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
            limits=limits,
        )
        client.publish = self.publish_speech
        self.input_lock: asyncio.Lock = asyncio.Lock()
        self.next_input_sequence: int = 0
        self.delivery_units: deque[Unit] = deque()
        self.audio_end_ms: float = 0.0
        self.input_ended: bool = False

    async def publish_speech(self, output: OutputChunk) -> None:
        assert self.output_sink is not None
        payload: TalkerStepPayload = output.payload
        source_sequence = payload["source_seq"]
        # note (bianyutong): Late speech can arrive after input_done clears active_unit.
        while (
            self.delivery_units
            and self.delivery_units[0].pipeline_sequence < source_sequence
        ):
            self.delivery_units.popleft()
        unit = self.delivery_units[0] if self.delivery_units else None
        if unit is not None and unit.pipeline_sequence != source_sequence:
            unit = None
        else:
            pass
        for event in self.output_converter(output):
            await self.output_sink(event, unit)

    async def build_open_request(self, config: SessionConfiguration) -> OmniRequest:
        return await asyncio.to_thread(self.request_builder, config)

    async def process(self, unit: Unit) -> int:
        async with self.input_lock:
            unit = replace(unit, input_sequence=self.next_input_sequence)
            self.delivery_units.append(replace(unit, pcm=b"", images=()))
            consumed = await super().process(unit)
            self.next_input_sequence += 1
            self.audio_end_ms = samples_to_ms(
                unit.start_sample + consumed, INPUT_SAMPLE_RATE_HZ
            )
            self.input_ended = unit.eos
            return consumed

    async def insert_message(self, message: InsertPayload) -> None:
        """Insert a text message that the next audio unit carries into the Thinker."""
        await self.process_chunk(
            TimedChunk(
                modality="text",
                t_start_ms=self.audio_end_ms,
                duration_ms=0.0,
                seq=self.next_input_sequence,
                payload=message,
                format=AMPHIONLIVE_INSERT_FORMAT,
            ),
        )
        self.next_input_sequence += 1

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
            elif len(output) > MAX_CALL_OUTPUT_CHARACTERS:
                raise ProtocolError(
                    "invalid_request",
                    f"function call output exceeds {MAX_CALL_OUTPUT_CHARACTERS} characters",
                    "item.output",
                )
            else:
                self.output_converter.tool_output_rejected = False
                await self.insert_message(
                    {"role": "tool", "text": output, "spoken": None}
                )
                if self.output_converter.tool_output_rejected:
                    raise ProtocolError(
                        "invalid_request",
                        "function call output exceeds remaining context",
                        "item.output",
                    )
                else:
                    self.output_converter.unanswered_call_ids.remove(call_id)


class WarmupAdapterFactory(Protocol):
    def __call__(self, limits: SessionLimits) -> AmphionLiveRealtimeAdapter: ...


async def warm_up(
    create_adapter: WarmupAdapterFactory,
    max_sessions: int,
    timeout_seconds: float,
) -> None:
    """Open and step 1 to max_sessions silent sessions and run one text-insert extend before admission."""

    async def discard_output(event: OutputEvent, unit: Unit | None = None) -> None:
        if isinstance(event, TurnFailure):
            raise RuntimeError(event.message)
        else:
            pass

    # note (bianyutong): A bundle may package no voice, so every warmup session clones two seconds of an 8 kHz Nyquist tone.
    reference = io.BytesIO()
    with wave.open(reference, "wb") as reference_wav:
        reference_wav.setnchannels(1)
        reference_wav.setsampwidth(PCM16_BYTES_PER_SAMPLE)
        reference_wav.setframerate(INPUT_SAMPLE_RATE_HZ)
        reference_wav.writeframes(b"\x00\x40\x00\xc0" * INPUT_SAMPLE_RATE_HZ)
    session: SessionConfiguration = {
        "audio": {
            "input": {"format": {"type": "audio/pcm", "rate": INPUT_SAMPLE_RATE_HZ}}
        },
        "sglang": {
            "reference_audio": AudioReference(
                media_type="audio/wav",
                data=base64.b64encode(reference.getvalue()).decode(),
            )
        },
    }
    limits = SessionLimits(
        max_output_chunks=AMPHIONLIVE_MAX_OUTPUT_CHUNKS,
        max_output_bytes=AMPHIONLIVE_MAX_OUTPUT_BYTES,
        operation_timeout_s=timeout_seconds,
    )
    pcm = bytes(FRAME_SAMPLES * PCM16_BYTES_PER_SAMPLE)

    async def step_unit(adapter: AmphionLiveRealtimeAdapter, unit_index: int) -> None:
        await adapter.process(
            Unit(
                index=unit_index,
                start_sample=unit_index * FRAME_SAMPLES,
                pcm=pcm,
                real_samples=FRAME_SAMPLES,
            )
        )

    for batch_size in range(1, max_sessions + 1):
        adapters = [create_adapter(limits) for _ in range(batch_size)]
        try:
            async with asyncio.TaskGroup() as tasks:
                for index, adapter in enumerate(adapters):
                    tasks.create_task(
                        adapter.open(
                            f"amphionlive-warmup-{batch_size}-{index}",
                            session,
                            discard_output,
                        )
                    )
            for unit_index in range(WARMUP_UNITS_PER_SESSION):
                async with asyncio.TaskGroup() as tasks:
                    for adapter in adapters:
                        tasks.create_task(step_unit(adapter, unit_index))
            if batch_size == 1:
                # note (bianyutong): Silent audio alone never exercises a text insert.
                await adapters[0].insert_message(
                    {"role": "user", "text": "a", "spoken": None}
                )
                await step_unit(adapters[0], WARMUP_UNITS_PER_SESSION)
            else:
                pass
        except ExceptionGroup as exc:
            raise RuntimeError(
                f"AmphionLive warmup failed at batch size {batch_size}"
            ) from exc
        finally:
            close_results = await asyncio.gather(
                *(adapter.close() for adapter in adapters), return_exceptions=True
            )
        for close_result in close_results:
            if isinstance(close_result, Exception):
                raise RuntimeError(
                    "Failed to close AmphionLive warmup session"
                ) from close_result
            else:
                pass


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

    spec = AmphionLiveSpec.from_model_dir(pipeline_config.model_path)
    contract = FrontendContract.from_file(
        spec.frontend_contract_path, expected_sha256=spec.frontend_contract_sha256
    )

    def create_adapter(
        limits: SessionLimits = resolved_limits,
    ) -> AmphionLiveRealtimeAdapter:
        return AmphionLiveRealtimeAdapter(
            AmphionLiveControlProxyClient(client),
            pipeline_config,
            limits,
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
            function_names=tuple(schema.name for schema in contract.tool_schemas),
        ),
        adapter_factory=create_adapter,
        limits=runtime_limits_for_pipeline(
            pipeline_config,
            RuntimeLimits(cleanup_timeout_s=resolved_limits.operation_timeout_s),
        ),
        session_limits=resolved_limits,
        max_connections=pipeline_config.max_sessions,
        warmup=partial(warm_up, create_adapter, pipeline_config.max_sessions),
    )


__all__ = [
    "AMPHIONLIVE_MAX_OUTPUT_BYTES",
    "AMPHIONLIVE_MAX_OUTPUT_CHUNKS",
    "AmphionLiveRealtimeAdapter",
    "build_session_request",
    "create_realtime_deployment",
    "decode_reference_wav_to_pcm16",
    "discover_packaged_voices",
]
