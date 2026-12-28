# SPDX-License-Identifier: Apache-2.0
"""Expose Haru frames through the shared realtime session protocol."""

import asyncio
import base64
import io
import secrets
import sys
import wave
from dataclasses import replace
from functools import partial

import numpy as np

from sglang_omni.client.client import Client
from sglang_omni.models.haru.config import (
    INPUT_FRAME_SAMPLES,
    NATIVE_UNIT_MILLISECONDS,
    SAMPLE_RATE_HZ,
    HaruPipelineConfig,
    HaruSampling,
)
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import OutputChunk, SessionLimits
from sglang_omni.serve.realtime.adapters import CoordinatorAdapter
from sglang_omni.serve.realtime.manager import (
    RealtimeDeployment,
    runtime_limits_for_pipeline,
)
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    AudioFinished,
    OutputEvent,
    ResponseFinished,
    ResponseStarted,
    ResponseStatus,
    TextDelta,
    TextFinished,
    TurnFailure,
)
from sglang_omni.serve.realtime.schema import AudioReference, SessionConfiguration
from sglang_omni.serve.realtime.types import (
    MAX_BUFFERED_INPUT_S,
    PCM16_BYTES_PER_SAMPLE,
    Capabilities,
    OutputSink,
    RuntimeLimits,
    Unit,
)

# Note (Junnan Li): The widest seed HaruSampling accepts.
SEED_BITS = 63
# note (Haoling Pu): Haru's text runs ahead of its speech, so a response ends on 2 s of quiet output audio, not on PAD tokens.
TURN_END_QUIET_FRAMES = 15
# note (Haoling Pu): Measured on Haru-4B: listening frames have RMS p99 13-24 and speech frames a median of 1,300 or more; every threshold from 75 to 400 ends the same responses.
QUIET_FRAME_RMS = 100


def build_session_request(
    pipeline_config: HaruPipelineConfig, session_config: SessionConfiguration
) -> OmniRequest:
    extension = session_config.get("sglang", {})
    sampling = HaruSampling.model_validate(
        {
            **pipeline_config.sampling.model_dump(),
            **extension.get("sampling", {}),
        }
    )
    if sampling.seed is None:
        # Note (Junnan Li): Chosen before the request is broadcast, so every tensor-parallel rank draws the same noise.
        sampling.seed = secrets.randbits(SEED_BITS)
    else:
        pass
    params: dict[str, object] = {
        **sampling.model_dump(),
        "instructions": session_config.get(
            "instructions", pipeline_config.instructions
        ),
    }
    reference_audio = extension.get("reference_audio")
    tts_reference_audio = extension.get("tts_reference_audio")
    if reference_audio is not None and tts_reference_audio is not None:
        raise ValueError("Haru has one voice reference per session")
    else:
        reference_audio = reference_audio or tts_reference_audio
    if reference_audio is not None:
        params["reference_audio"] = reference_audio.data
    else:
        pass
    return OmniRequest(inputs=None, params=params)


class HaruOutput:
    def __init__(self) -> None:
        self.response_id: str | None = None
        self.response_number = 0
        self.transcript = ""
        self.has_audio = False
        self.has_spoken = False
        self.quiet_frames = 0

    def __call__(self, output: OutputChunk) -> list[OutputEvent]:
        payload = output.payload
        if not isinstance(payload, dict):
            raise ValueError("Haru output must contain PCM16 and text")
        else:
            pcm, text = payload.get("pcm"), payload.get("text")
        if not isinstance(pcm, bytes) or not isinstance(text, str):
            raise ValueError("Haru output must contain PCM16 and text")
        elif not pcm and not text:
            return []
        else:
            pass
        events: list[OutputEvent] = []
        if self.response_id is None:
            identity = output.session_identity
            self.response_id = (
                f"{identity.id}-o{identity.open_index}-r{self.response_number}"
            )
            events.append(ResponseStarted(self.response_id))
        else:
            pass
        response_id = self.response_id
        item_id = response_id + "-message"
        if pcm:
            self.has_audio = True
            events.append(AudioDelta(response_id, item_id, pcm))
            samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
            is_quiet = float(np.sqrt(np.mean(np.square(samples)))) < QUIET_FRAME_RMS
        else:
            is_quiet = True
        if text:
            self.transcript += text
            events.append(TextDelta(response_id, item_id, text))
            self.has_spoken = True
            self.quiet_frames = 0
        elif not is_quiet:
            self.quiet_frames = 0
        elif self.has_spoken:
            self.quiet_frames += 1
        else:
            pass
        if self.quiet_frames == TURN_END_QUIET_FRAMES:
            # note (Haoling Pu): The audio stream goes on in the next response, so the pause reason tells a client to keep playing what it has buffered.
            events.extend(self.finish("completed", "pause"))
        else:
            pass
        return events

    def finish(self, status: ResponseStatus, reason: str) -> list[OutputEvent]:
        response_id = self.response_id
        if response_id is None:
            return []
        else:
            pass
        item_id = response_id + "-message"
        events: list[OutputEvent] = [
            TextFinished(response_id, item_id, self.transcript)
        ]
        if self.has_audio:
            events.append(AudioFinished(response_id, item_id))
        else:
            pass
        events.append(
            ResponseFinished(
                response_id=response_id,
                item_id=item_id,
                text=self.transcript,
                has_audio=self.has_audio,
                status=status,
                reason=reason,
            )
        )
        self.response_id = None
        self.response_number += 1
        self.transcript = ""
        self.has_audio = False
        self.has_spoken = False
        self.quiet_frames = 0
        return events


class HaruRealtimeAdapter(CoordinatorAdapter):
    def __init__(
        self,
        client: Client,
        pipeline_config: HaruPipelineConfig,
        *,
        session_limits: SessionLimits | None = None,
    ) -> None:
        self.haru_output = HaruOutput()
        self.publish_first_frame = pipeline_config.sampling.speak_first
        self.initial_events: list[OutputEvent] = []
        self.response_lock = asyncio.Lock()
        self.input_sequence_offset = 1
        super().__init__(
            client,
            request_builder=partial(build_session_request, pipeline_config),
            output_converter=self.haru_output,
            input_sample_rate_hz=SAMPLE_RATE_HZ,
            atomic_consumption=True,
            limits=session_limits,
        )

    async def open(
        self, session_id: str, config: SessionConfiguration, emit: OutputSink
    ) -> None:
        async def collect_initial_output(
            event: OutputEvent, unit: Unit | None = None
        ) -> None:
            self.initial_events.append(event)

        self.publish_first_frame = (
            config.get("sglang", {})
            .get("sampling", {})
            .get("speak_first", self.publish_first_frame)
        )
        await super().open(session_id, config, collect_initial_output)
        self.input_sequence_offset = 1
        # Note (wbn): Frame zero comes from prompt prefill, before any caller samples.
        await super().process(Unit(index=0, start_sample=0, pcm=b"", real_samples=0))
        if not self.initial_events:
            # Note: On a paged backend the prompt may have been split at its last
            # full page to snapshot recurrent state; finish the remaining chunk.
            self.input_sequence_offset = 2
            await super().process(
                Unit(index=1, start_sample=0, pcm=b"", real_samples=0)
            )
        else:
            pass
        self.output_sink = emit

    def startup_output(self) -> tuple[OutputEvent, ...]:
        if self.publish_first_frame:
            events = tuple(self.initial_events)
            self.initial_events.clear()
            return events
        else:
            return ()

    async def process(self, unit: Unit) -> int:
        assert self.output_sink is not None
        async with self.response_lock:
            for event in self.initial_events:
                await self.output_sink(event, unit)
            self.initial_events.clear()
            consumed_samples = await super().process(
                replace(
                    unit,
                    input_sequence=unit.pipeline_sequence + self.input_sequence_offset,
                )
            )
            if unit.eos:
                for event in self.haru_output.finish("completed", "stop"):
                    await self.output_sink(event, unit)
            else:
                pass
            return consumed_samples

    async def cancel(self) -> None:
        assert self.output_sink is not None
        async with self.response_lock:
            if self.initial_events:
                return
            else:
                for event in self.haru_output.finish("cancelled", "cancelled"):
                    await self.output_sink(event)


# note (Haoling Pu): About 300 tokens, like a persona card. A prompt this long prefilled beside four or more frames makes the GDN conv1d use its block table, whose Triton kernel variants would otherwise compile on every tensor-parallel rank after ready on a cold cache, stalling every open call for about 400 ms.
WARM_UP_INSTRUCTIONS = " ".join(
    ["You are a friendly voice assistant who answers briefly."] * 30
)


async def warm_up(
    client: Client, pipeline_config: HaruPipelineConfig, timeout_seconds: float
) -> None:
    """Step every frame batch size up to max_sessions, and card-length prompts beside the frames of open conversations, before admission."""
    max_sessions = pipeline_config.max_sessions

    async def discard_output(event: OutputEvent, unit: Unit | None = None) -> None:
        if isinstance(event, TurnFailure):
            raise RuntimeError(event.message)
        else:
            pass

    # Note (Junnan Li): One second of a full-band tone. Silence is trimmed off a voice reference, which would leave the prompt no reference to encode.
    reference = io.BytesIO()
    with wave.open(reference, "wb") as reference_wav:
        reference_wav.setnchannels(1)
        reference_wav.setsampwidth(PCM16_BYTES_PER_SAMPLE)
        reference_wav.setframerate(SAMPLE_RATE_HZ)
        reference_wav.writeframes(b"\x00\x40\x00\xc0" * (SAMPLE_RATE_HZ // 2))
    session: SessionConfiguration = {
        "instructions": WARM_UP_INSTRUCTIONS,
        "audio": {"input": {"format": {"type": "audio/pcm", "rate": SAMPLE_RATE_HZ}}},
        "sglang": {
            "reference_audio": AudioReference(
                media_type="audio/wav",
                data=base64.b64encode(reference.getvalue()).decode(),
            )
        },
    }
    pcm = bytes(INPUT_FRAME_SAMPLES * PCM16_BYTES_PER_SAMPLE)
    adapters = [
        HaruRealtimeAdapter(
            client,
            pipeline_config,
            session_limits=SessionLimits(operation_timeout_s=timeout_seconds),
        )
        for _ in range(max_sessions)
    ]
    frame_counts = [0] * max_sessions
    joined: list[asyncio.Task[None]] = []

    async def step_frame(index: int) -> None:
        frame_index = frame_counts[index]
        frame_counts[index] += 1
        await adapters[index].process(
            Unit(
                index=frame_index,
                start_sample=frame_index * INPUT_FRAME_SAMPLES,
                pcm=pcm,
                real_samples=INPUT_FRAME_SAMPLES,
            )
        )

    async def step_until_all_joined(index: int) -> None:
        while len(joined) < max_sessions:
            await step_frame(index)

    try:
        for index, adapter in enumerate(adapters):
            await adapter.open(f"haru-warmup-{index}", session, discard_output)
            joined.append(asyncio.create_task(step_until_all_joined(index)))
        await asyncio.gather(*joined)
        for batch_size in range(1, max_sessions + 1):
            await asyncio.gather(*(step_frame(index) for index in range(batch_size)))
    finally:
        for conversation in joined:
            conversation.cancel()
        await asyncio.gather(*joined, return_exceptions=True)
        for adapter in adapters:
            await adapter.close()


def create_realtime_deployment(
    client: Client, pipeline_config: HaruPipelineConfig
) -> RealtimeDeployment:
    return RealtimeDeployment(
        capabilities=Capabilities(
            input_sample_rate_hz=SAMPLE_RATE_HZ,
            output_sample_rate_hz=SAMPLE_RATE_HZ,
            native_input_frame_samples=INPUT_FRAME_SAMPLES,
            native_unit_ms=NATIVE_UNIT_MILLISECONDS,
            tail_policy="pad",
            output_modalities=("audio", "text"),
            max_granted_modalities=2,
            sampling_parameters=tuple(HaruSampling.model_fields),
            supports_reference_audio=True,
            supports_cancel=True,
        ),
        adapter_factory=partial(HaruRealtimeAdapter, client, pipeline_config),
        limits=runtime_limits_for_pipeline(
            pipeline_config,
            RuntimeLimits(
                max_input_bytes=MAX_BUFFERED_INPUT_S
                * SAMPLE_RATE_HZ
                * PCM16_BYTES_PER_SAMPLE,
                # note (Haoling Pu): Haru-122B can write text on every frame for tens of minutes without going quiet, so a response's text has no cap of its own; at one text token per frame, the context length bounds it.
                max_history_chars=sys.maxsize,
            ),
        ),
        max_connections=pipeline_config.max_sessions,
        warmup=partial(warm_up, client, pipeline_config),
    )
