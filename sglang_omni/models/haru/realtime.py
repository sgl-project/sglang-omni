# SPDX-License-Identifier: Apache-2.0
"""Expose Haru frames through the shared realtime session protocol."""

import asyncio
import base64
import io
import logging
import secrets
import sys
import wave
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from sglang_omni.admission import SessionCapacityExhaustedError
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
from sglang_omni.serve.realtime.constants import CLOSE_REASON_SESSION_IDLE_TIMEOUT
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
from sglang_omni.serve.realtime.reference_audio import MAX_REFERENCE_AUDIO_BYTES
from sglang_omni.serve.realtime.schema import AudioReference, SessionConfiguration
from sglang_omni.serve.realtime.types import (
    MAX_BUFFERED_INPUT_S,
    PCM16_BYTES_PER_SAMPLE,
    Capabilities,
    InteractionAdapter,
    OutputSink,
    ProtocolError,
    RuntimeLimits,
    Unit,
)

logger = logging.getLogger(__name__)

# Note (Junnan Li): The widest seed HaruSampling accepts.
SEED_BITS = 63
# note (Haoling Pu): Haru's text runs ahead of its speech, so a response ends on 2 s of quiet output audio, not on PAD tokens.
TURN_END_QUIET_FRAMES = 15
# note (Haoling Pu): Measured on Haru-4B: listening frames have RMS p99 13-24 and speech frames a median of 1,300 or more; every threshold from 75 to 400 ends the same responses.
QUIET_FRAME_RMS = 100


def session_params(
    pipeline_config: HaruPipelineConfig, session_config: SessionConfiguration
) -> dict[str, object]:
    extension = session_config.get("sglang", {})
    sampling = HaruSampling.model_validate(
        {
            **pipeline_config.sampling.model_dump(),
            **extension.get("sampling", {}),
        }
    )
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
    return params


def build_session_request(
    pipeline_config: HaruPipelineConfig, session_config: SessionConfiguration
) -> OmniRequest:
    params = session_params(pipeline_config, session_config)
    if params["seed"] is None:
        # Chosen before the request is broadcast so all tensor-parallel ranks use it.
        params["seed"] = secrets.randbits(SEED_BITS)
    else:
        pass
    return OmniRequest(inputs=None, params=params)


class HaruOutput:
    def __init__(self) -> None:
        self.client_session_id: str | None = None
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
            session_id = self.client_session_id or identity.id
            self.response_id = (
                f"{session_id}-o{identity.open_index}-r{self.response_number}"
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
        # Note (wbn): Frame zero comes from prompt prefill, before any caller samples.
        await super().process(Unit(index=0, start_sample=0, pcm=b"", real_samples=0))
        self.output_sink = emit

    def attach(self, session_id: str, emit: OutputSink) -> None:
        """Bind a prepared backend session and its buffered frame to a client."""
        assert self.session_identity is not None
        self.output_sink = emit
        self.haru_output.client_session_id = session_id
        old_id = self.haru_output.response_id
        if old_id is None:
            return
        else:
            pass
        response_id = session_id + old_id.removeprefix(self.session_identity.id)
        self.haru_output.response_id = response_id
        for index, event in enumerate(self.initial_events):
            if isinstance(event, ResponseStarted):
                self.initial_events[index] = replace(event, response_id=response_id)
            elif isinstance(event, (AudioDelta, TextDelta)):
                self.initial_events[index] = replace(
                    event, response_id=response_id, item_id=response_id + "-message"
                )
            else:
                pass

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
                replace(unit, input_sequence=unit.pipeline_sequence + 1)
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


class HaruWarmSessionPool:
    """One prepared session for the configured reference, prompt and sampling."""

    def __init__(self, client: Client, pipeline_config: HaruPipelineConfig) -> None:
        self.client = client
        self.pipeline_config = pipeline_config
        self.lock = asyncio.Lock()
        self.active = 0
        self.prepared: HaruRealtimeAdapter | None = None
        self.params: dict[str, object] | None = None
        self.reference = self.read_reference(pipeline_config.warm_session_reference_wav)
        self.refill_task: asyncio.Task[None] | None = None
        self.refilling = False
        self.background_tasks: set[asyncio.Task[None]] = set()
        self.closing_tasks: set[asyncio.Task[None]] = set()
        self.stopping = False

    def track_background_task(self, task: asyncio.Task[None]) -> None:
        self.background_tasks.add(task)
        task.add_done_callback(self.background_tasks.discard)

    def track_closing_task(self, task: asyncio.Task[None]) -> None:
        self.closing_tasks.add(task)
        task.add_done_callback(self.closing_tasks.discard)
        self.track_background_task(task)

    def new_adapter(self) -> HaruRealtimeAdapter:
        return HaruRealtimeAdapter(self.client, self.pipeline_config)

    @staticmethod
    def read_reference(filename: str | None) -> AudioReference | None:
        if filename is None:
            return None
        else:
            pass
        with Path(filename).open("rb") as stream:
            audio = stream.read(MAX_REFERENCE_AUDIO_BYTES + 1)
        if len(audio) > MAX_REFERENCE_AUDIO_BYTES:
            raise ValueError("Haru warm-session reference exceeds the audio size limit")
        else:
            pass
        return AudioReference(
            media_type="audio/wav", data=base64.b64encode(audio).decode()
        )

    def resolve_reference(self, config: SessionConfiguration) -> SessionConfiguration:
        extension = config.get("sglang", {})
        if "voice" not in extension:
            return config
        else:
            pass
        if (
            self.reference is None
            or extension["voice"] != self.pipeline_config.warm_session_voice
        ):
            raise ProtocolError(
                "not_applicable", "voice is unavailable", "session.sglang.voice"
            )
        else:
            pass
        if "reference_audio" in extension or "tts_reference_audio" in extension:
            raise ProtocolError(
                "invalid_request",
                "choose a voice or a reference WAV",
                "session.sglang.voice",
            )
        else:
            pass
        return {**config, "sglang": {**extension, "reference_audio": self.reference}}

    async def open_prepared(
        self, limits: RuntimeLimits
    ) -> tuple[HaruRealtimeAdapter, dict[str, object]]:
        assert self.reference is not None
        config: SessionConfiguration = {
            "audio": {
                "input": {"format": {"type": "audio/pcm", "rate": SAMPLE_RATE_HZ}}
            },
            "sglang": {"reference_audio": self.reference},
        }
        adapter = self.new_adapter()
        adapter.set_limits(limits)

        async def record_failure(event: OutputEvent, unit: Unit | None = None) -> None:
            if isinstance(event, TurnFailure):
                expired = event.code == CLOSE_REASON_SESSION_IDLE_TIMEOUT
                if expired:
                    logger.info(
                        "Prepared Haru session expired (%s); invalidating warm slot",
                        event.message,
                    )
                else:
                    logger.warning(
                        "Prepared Haru session failed (%s): %s",
                        event.code,
                        event.message,
                    )
                self.schedule_invalidation(adapter, limits, expired=expired)
            else:
                pass

        try:
            await adapter.open(
                "haru-prepared-" + secrets.token_hex(16), config, record_failure
            )
        except BaseException:
            await adapter.close()
            raise
        return adapter, session_params(self.pipeline_config, config)

    async def prepare(self, limits: RuntimeLimits) -> None:
        adapter, params = await self.open_prepared(limits)
        stored = False
        try:
            async with self.lock:
                if not self.stopping and self.active == 0 and self.prepared is None:
                    self.params = params
                    self.prepared = adapter
                    stored = True
                    logger.info("Prepared Haru warm session")
                else:
                    pass
        finally:
            if not stored:
                await adapter.close()
            else:
                pass

    def schedule_invalidation(
        self, adapter: HaruRealtimeAdapter, limits: RuntimeLimits, *, expired: bool
    ) -> None:
        if self.stopping:
            return
        else:
            pass
        task = asyncio.create_task(
            self.invalidate_prepared(adapter, limits, expired=expired)
        )
        self.track_background_task(task)

    async def invalidate_prepared(
        self, adapter: HaruRealtimeAdapter, limits: RuntimeLimits, *, expired: bool
    ) -> None:
        close_task: asyncio.Task[None] | None = None
        async with self.lock:
            if self.prepared is not adapter:
                return
            else:
                pass
            self.prepared = None
            close_task = asyncio.create_task(adapter.close())
            self.track_closing_task(close_task)
        try:
            await close_task
        except Exception:
            logger.warning(
                "Failed to close invalidated Haru warm session", exc_info=True
            )
        async with self.lock:
            delay = self.pipeline_config.warm_session_refill_idle_s
            should_replenish = expired or delay is not None
            if (
                should_replenish
                and not self.stopping
                and self.active == 0
                and self.prepared is None
                and self.refill_task is None
            ):
                self.refill_task = asyncio.create_task(
                    self.refill_when_idle(delay or 0.0, limits)
                )
            else:
                pass

    async def acquire(
        self, config: SessionConfiguration, fallback: HaruRealtimeAdapter
    ) -> HaruRealtimeAdapter:
        params = session_params(self.pipeline_config, config)
        evicted_close_task: asyncio.Task[None] | None = None
        closing_to_wait: tuple[asyncio.Task[None], ...] = ()
        async with self.lock:
            if self.active >= self.pipeline_config.max_sessions:
                raise SessionCapacityExhaustedError("Haru has no free session slots")
            else:
                pass
            if self.refill_task is not None:
                cancelled_refill = self.refill_task
                was_refilling = self.refilling
                self.refill_task = None
                self.refilling = False
                if was_refilling:
                    self.track_closing_task(cancelled_refill)
                else:
                    self.track_background_task(cancelled_refill)
                cancelled_refill.cancel()
            else:
                pass
            prepared = self.prepared
            if prepared is not None:
                usable = not prepared.is_closing and prepared.reader_error is None
                if (
                    usable
                    and self.params == params
                    and prepared.limits == fallback.limits
                ):
                    self.prepared = None
                    self.active += 1
                    logger.info("Claimed Haru warm session")
                    return prepared
                else:
                    pass
                if (
                    not usable
                    or self.active + 1 + len(self.closing_tasks)
                    >= self.pipeline_config.max_sessions
                ):
                    self.prepared = None
                    evicted_close_task = asyncio.create_task(prepared.close())
                    self.track_closing_task(evicted_close_task)
                else:
                    pass
            else:
                pass
            reserved_slots = (
                self.active
                + 1
                + (1 if self.prepared is not None else 0)
                + len(self.closing_tasks)
            )
            if reserved_slots > self.pipeline_config.max_sessions:
                closing_to_wait = tuple(self.closing_tasks)
            else:
                pass
            self.active += 1

        try:
            if evicted_close_task is not None:
                await evicted_close_task
            else:
                pass
            other_closing = tuple(
                task for task in closing_to_wait if task is not evicted_close_task
            )
            if other_closing:
                await asyncio.gather(*other_closing, return_exceptions=True)
            else:
                pass
        except BaseException:
            self.release(fallback.limits)
            raise
        return fallback

    def release(self, limits: RuntimeLimits) -> None:
        self.active -= 1
        delay = self.pipeline_config.warm_session_refill_idle_s
        if (
            delay is not None
            and self.active == 0
            and self.prepared is None
            and self.refill_task is None
            and not self.stopping
        ):
            self.refill_task = asyncio.create_task(self.refill_when_idle(delay, limits))
        else:
            pass

    async def refill_when_idle(self, delay: float, limits: RuntimeLimits) -> None:
        current_task = asyncio.current_task()
        try:
            if delay > 0:
                await asyncio.sleep(delay)
            else:
                pass
            while True:
                async with self.lock:
                    if (
                        self.stopping
                        or self.active != 0
                        or self.prepared is not None
                        or self.refill_task is not current_task
                    ):
                        return
                    else:
                        pass
                    pending_closes = tuple(self.closing_tasks)
                    if not pending_closes:
                        self.refilling = True
                        break
                    else:
                        pass
                await asyncio.gather(*pending_closes, return_exceptions=True)
            async with asyncio.timeout(limits.session_update_timeout_s):
                await self.prepare(limits)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("Haru warm-session refill failed", exc_info=True)
        finally:
            if self.refill_task is current_task:
                self.refilling = False
                self.refill_task = None
            else:
                pass

    async def shutdown(self) -> None:
        self.stopping = True
        refill_task = self.refill_task
        self.refill_task = None
        self.refilling = False
        tasks = list(self.background_tasks)
        if refill_task is not None:
            tasks.append(refill_task)
        else:
            pass
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        else:
            pass
        prepared = self.prepared
        self.prepared = None
        if prepared is not None:
            await prepared.close()
        else:
            pass


class HaruPoolAdapter(InteractionAdapter):
    def __init__(self, pool: HaruWarmSessionPool) -> None:
        self.pool = pool
        self.adapter = pool.new_adapter()
        self.acquired = False
        self.limits = RuntimeLimits()

    def set_limits(self, limits: RuntimeLimits) -> None:
        self.limits = limits
        self.adapter.set_limits(limits)

    async def open(
        self, session_id: str, config: SessionConfiguration, emit: OutputSink
    ) -> None:
        fallback = self.adapter
        config = self.pool.resolve_reference(config)
        self.adapter = await self.pool.acquire(config, fallback)
        self.acquired = True
        if self.adapter is fallback:
            await fallback.open(session_id, config, emit)
        else:
            self.adapter.attach(session_id, emit)

    def startup_output(self) -> tuple[OutputEvent, ...]:
        return self.adapter.startup_output()

    async def process(self, unit: Unit) -> int:
        return await self.adapter.process(unit)

    async def cancel(self) -> None:
        await self.adapter.cancel()

    async def close(self) -> None:
        if not self.acquired:
            return
        else:
            pass
        self.acquired = False
        try:
            await self.adapter.close()
        finally:
            self.pool.release(self.limits)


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
    limits = runtime_limits_for_pipeline(
        pipeline_config,
        RuntimeLimits(
            max_input_bytes=MAX_BUFFERED_INPUT_S
            * SAMPLE_RATE_HZ
            * PCM16_BYTES_PER_SAMPLE,
            # note (Haoling Pu): Haru-122B can write text on every frame for tens of minutes without going quiet, so a response's text has no cap of its own; at one text token per frame, the context length bounds it.
            max_history_chars=sys.maxsize,
        ),
    )
    pool = (
        HaruWarmSessionPool(client, pipeline_config)
        if pipeline_config.warm_session_reference_wav is not None
        else None
    )

    async def startup(timeout_seconds: float) -> None:
        await warm_up(client, pipeline_config, timeout_seconds)
        if pool is not None:
            await pool.prepare(limits)
        else:
            pass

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
            voices=(
                (pipeline_config.warm_session_voice,)
                if pipeline_config.warm_session_voice
                else ()
            ),
            supports_cancel=True,
        ),
        adapter_factory=(
            partial(HaruPoolAdapter, pool)
            if pool is not None
            else partial(HaruRealtimeAdapter, client, pipeline_config)
        ),
        limits=limits,
        max_connections=pipeline_config.max_sessions,
        warmup=startup,
        shutdown=pool.shutdown if pool is not None else None,
    )
