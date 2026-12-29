# SPDX-License-Identifier: Apache-2.0
"""Serves PersonaPlex over /v1/realtime as a native full-duplex session."""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np

from sglang_omni.client.client import Client
from sglang_omni.models.personaplex.architecture import SAMPLE_RATE, SAMPLES_PER_FRAME
from sglang_omni.models.personaplex.config import (
    LISTEN_NODE,
    PersonaPlexSessionPipelineConfig,
    PersonaPlexSessionSampling,
)
from sglang_omni.models.personaplex.prompts import is_moshi_checkpoint, packaged_voices
from sglang_omni.models.personaplex.session_hooks import (
    PERSONAPLEX_REPLY,
    SILENCES_AGENT,
)
from sglang_omni.models.weight_loader import resolve_model_path
from sglang_omni.platforms import current_platform
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import (
    OutputChunk,
    SessionIdentity,
    SessionLimits,
    TimedChunk,
)
from sglang_omni.proto.streams import CONTROL, INTERRUPT, SAY, SESSION_CONTROL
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
from sglang_omni.serve.realtime.overlapped import OverlappedFramesAdapter
from sglang_omni.serve.realtime.schema import SessionConfiguration
from sglang_omni.serve.realtime.types import (
    MS_PER_SECOND,
    PCM16_BYTES_PER_SAMPLE,
    Capabilities,
    ProtocolError,
    Unit,
)
from sglang_omni.utils.cpu import shorten_scheduler_slice

logger = logging.getLogger(__name__)

# One in the LM and one encoded ahead of it: enough for the LM never to wait for input.
MAX_UNANSWERED_UNITS = 2
# RMS of a PCM16 frame that counts as the caller speaking, about -40 dBFS.
CALLER_SPEECH_RMS = 330
# Frames of speech that tell the caller from a click.
MIN_CALLER_SPEECH_UNITS = 3


def build_session_request(
    config: PersonaPlexSessionPipelineConfig,
    session: SessionConfiguration,
    *,
    moshi: bool = False,
) -> OmniRequest:
    """The deployment's voice, role prompt and sampling under the session's own;
    the request takes offline PersonaPlex params. Moshi has no role prompt, so a
    Moshi session leaves the client's instructions out."""
    extension = session.get("sglang", {})
    params = {
        **config.sampling.model_dump(exclude_none=True),
        **extension.get("sampling", {}),
    }
    instructions = None if moshi else session.get("instructions", config.instructions)
    for name, value in (
        ("voice", extension.get("voice", config.voice)),
        ("instructions", instructions),
    ):
        if value is not None:
            params[name] = value
        else:
            pass
    return OmniRequest(inputs=None, params=params)


class PersonaPlexOutputConverter:
    """The agent's side of a session is one response: its audio every frame and the
    words it speaks as it speaks them, finished when the caller's input ends or the
    client cancels it. The output after a cancelled response is the next one."""

    def __init__(self) -> None:
        self.response_id: str | None = None
        self.item_id: str | None = None
        self.text = ""
        self.audio = False
        self.cancelled_responses = 0

    def __call__(self, output: OutputChunk) -> list[OutputEvent]:
        value = output.payload
        events: list[OutputEvent] = []
        if value["text"] or value["pcm"]:
            if self.response_id is None:
                session_identity = output.session_identity
                self.response_id = (
                    f"{session_identity.id}-o{session_identity.open_index}"
                )
                if self.cancelled_responses:
                    self.response_id += f"-r{self.cancelled_responses}"
                else:
                    pass
                self.item_id = self.response_id + "-message"
                events.append(ResponseStarted(self.response_id))
            else:
                pass
            if value["text"]:
                self.text += value["text"]
                events.append(TextDelta(self.response_id, self.item_id, value["text"]))
            else:
                pass
            if value["pcm"]:
                self.audio = True
                events.append(AudioDelta(self.response_id, self.item_id, value["pcm"]))
            else:
                pass
        else:
            pass
        if output.eos:
            events.extend(self.finish("completed", "input_audio_ended"))
        else:
            pass
        return events

    def finish(self, status: ResponseStatus, reason: str) -> list[OutputEvent]:
        """End the open response, if there is one."""
        if self.response_id is None:
            return []
        else:
            events: list[OutputEvent] = [
                TextFinished(self.response_id, self.item_id, self.text)
            ]
        if self.audio:
            events.append(AudioFinished(self.response_id, self.item_id))
        else:
            pass
        events.append(
            ResponseFinished(
                self.response_id, self.item_id, self.text, self.audio, status, reason
            )
        )
        self.response_id = None
        self.text = ""
        self.audio = False
        return events


@dataclass(kw_only=True)
class UnansweredUnit:
    unit: Unit | None
    is_withheld: bool


@dataclass(kw_only=True)
class Interruption:
    """What the caller did since a cancel that came after accepted_samples of input."""

    accepted_samples: int
    silent_units: int = 0
    spoken_units: int = 0

    def hear(self, pcm: bytes) -> None:
        self.silent_units += 1
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
        if samples.size and np.sqrt(np.mean(samples**2)) > CALLER_SPEECH_RMS:
            self.spoken_units += 1
        else:
            pass


class ReplyTaker(Protocol):
    async def __call__(self, output: OutputChunk) -> None: ...


class ReplyRelay:
    """The client of one adapter, which takes the replies itself: a reply can follow the confirmation of its input, where the shared adapter no longer takes it."""

    def __init__(self, client: Client, take_reply: ReplyTaker) -> None:
        self.client = client
        self.take_reply = take_reply
        self.open_session = client.open_session
        self.append_session = client.append_session
        self.control_session = client.control_session
        self.close_session = client.close_session

    async def session_outputs(
        self, session_identity: SessionIdentity
    ) -> AsyncIterator[OutputChunk]:
        async for output in self.client.session_outputs(session_identity):
            if output.kind == "data" and output.format in (None, PERSONAPLEX_REPLY):
                await self.take_reply(output)
            else:
                yield output


class PersonaPlexAdapter(CoordinatorAdapter):
    """Hands the LM text to speak in the session's voice."""

    async def say(self, text: str) -> None:
        if text.strip():
            await self.control_lm({"type": SAY, "text": text})
        else:
            raise ProtocolError("invalid_request", "the text to say is blank", "text")

    async def control_lm(self, payload: dict[str, str]) -> None:
        assert self.session_identity is not None
        await self.client.control_session(
            self.session_identity,
            TimedChunk(CONTROL, 0, 0, 0, payload, format=SESSION_CONTROL),
        )


class OverlappedPersonaPlexAdapter(PersonaPlexAdapter, OverlappedFramesAdapter):
    """Speaks given text in a pipeline whose stages work on consecutive units at once."""


class PersonaPlexRealtimeAdapter(PersonaPlexAdapter):
    """Keeps at most MAX_UNANSWERED_UNITS units in the pipeline, and cancels a reply without stopping the session: the model hears every caller frame, and its own next frames are silent."""

    def __init__(
        self,
        client: Client,
        pipeline_config: PersonaPlexSessionPipelineConfig,
        *,
        moshi: bool,
        limits: SessionLimits | None = None,
    ) -> None:
        self.reply = PersonaPlexOutputConverter()
        self.cancel_silence_frames = pipeline_config.cancel_silence_frames
        self.max_cancel_silence_frames = pipeline_config.max_cancel_silence_frames
        self.interruption: Interruption | None = None
        # Without the split, a unit's reply comes before the confirmation process waits for.
        self.max_unanswered_units = (
            MAX_UNANSWERED_UNITS if LISTEN_NODE in pipeline_config.session_nodes else 1
        )
        self.unanswered: deque[UnansweredUnit] = deque()
        self.has_answered = asyncio.Event()
        super().__init__(
            ReplyRelay(client, self.take_reply),
            request_builder=lambda session: build_session_request(
                pipeline_config, session, moshi=moshi
            ),
            output_converter=self.reply,
            input_sample_rate_hz=SAMPLE_RATE,
            atomic_consumption=True,
            limits=limits,
            plugin_output_ports=pipeline_config.plugin_output_ports(),
        )

    async def take_reply(self, output: OutputChunk) -> None:
        assert self.output_sink is not None
        answered = self.unanswered.popleft()
        if not answered.is_withheld:
            for event in self.reply(output):
                await self.output_sink(event, answered.unit)
        else:
            pass
        if self.unit_answered is not None:
            self.unit_answered()
        else:
            pass
        self.has_answered.set()

    async def cancel_at_input(self, accepted_samples: int) -> None:
        """End the open response now; the units already accepted and the silent ones after them are not sent, and given text not yet spoken is dropped."""
        assert self.output_sink is not None
        await self.control_lm({"type": INTERRUPT})
        cancelled = self.reply.finish("cancelled", "client_cancelled")
        if cancelled:
            self.reply.cancelled_responses += 1
            self.interruption = Interruption(accepted_samples=accepted_samples)
            for waiting in self.unanswered:
                waiting.is_withheld = True
        else:
            pass
        for event in cancelled:
            await self.output_sink(event)

    async def process_chunk(
        self, timed_chunk: TimedChunk, unit: Unit | None = None
    ) -> None:
        is_silenced = unit is not None and self.is_silenced(unit)
        if is_silenced:
            timed_chunk = replace(
                timed_chunk,
                payload={"pcm": timed_chunk.payload, SILENCES_AGENT: True},
            )
        else:
            pass
        self.unanswered.append(UnansweredUnit(unit=unit, is_withheld=is_silenced))
        await super().process_chunk(timed_chunk, unit)
        await self.wait_for_answers(
            max_unanswered=0 if timed_chunk.eos else self.max_unanswered_units - 1
        )

    def is_silenced(self, unit: Unit) -> bool:
        """Whether the agent stays silent in this unit: until the caller has spoken after the interruption, so that the model answers that instead of ending its old sentence."""
        interruption = self.interruption
        if interruption is None:
            return False
        elif unit.start_sample < interruption.accepted_samples:
            return True
        elif interruption.silent_units >= self.max_cancel_silence_frames or (
            interruption.silent_units >= self.cancel_silence_frames
            and interruption.spoken_units >= MIN_CALLER_SPEECH_UNITS
        ):
            self.interruption = None
            return False
        else:
            interruption.hear(unit.pcm)
            return True

    async def wait_for_answers(self, *, max_unanswered: int) -> None:
        while len(self.unanswered) > max_unanswered:
            if self.is_closing:
                raise asyncio.CancelledError
            elif self.output_reader_task is None or self.output_reader_task.done():
                raise self.reader_error or RuntimeError("session output stream closed")
            else:
                self.has_answered.clear()
            answer = asyncio.create_task(self.has_answered.wait())
            try:
                await asyncio.wait(
                    (answer, self.output_reader_task),
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                answer.cancel()


async def warm_up_session(
    adapter: PersonaPlexRealtimeAdapter, *, num_units: int
) -> None:
    """Run a throwaway silent conversation, so that the first caller does not wait for the stages' first use."""

    async def discard_output(event: OutputEvent, unit: Unit | None = None) -> None:
        if isinstance(event, TurnFailure):
            raise RuntimeError(event.message)
        else:
            pass

    try:
        await adapter.open(
            "personaplex-warmup",
            {
                "audio": {
                    "input": {"format": {"type": "audio/pcm", "rate": SAMPLE_RATE}}
                }
            },
            discard_output,
        )
        for index in range(num_units):
            await adapter.process(
                Unit(
                    index=index,
                    start_sample=index * SAMPLES_PER_FRAME,
                    pcm=bytes(SAMPLES_PER_FRAME * PCM16_BYTES_PER_SAMPLE),
                    real_samples=SAMPLES_PER_FRAME,
                )
            )
        await adapter.wait_for_answers(max_unanswered=0)
    finally:
        await adapter.close()


def create_realtime_deployment(
    client: Client, pipeline_config: PersonaPlexSessionPipelineConfig
) -> RealtimeDeployment:
    model_dir = resolve_model_path(pipeline_config.model_path)
    moshi = is_moshi_checkpoint(model_dir)
    if moshi and (pipeline_config.voice or pipeline_config.instructions):
        raise ValueError(
            "Moshi takes no voice or instructions: its conversations start without a prompt"
        )
    else:
        pass
    overlaps_units = pipeline_config.overlaps_units()
    capabilities = Capabilities(
        input_sample_rate_hz=SAMPLE_RATE,
        output_sample_rate_hz=SAMPLE_RATE,
        output_modalities=("audio", "text"),
        native_unit_ms=SAMPLES_PER_FRAME * MS_PER_SECOND // SAMPLE_RATE,
        tail_policy="pad",
        sampling_parameters=tuple(PersonaPlexSessionSampling.model_fields),
        voices=() if moshi else packaged_voices(model_dir),
        plugin_output_ports=pipeline_config.plugin_output_ports(),
        supports_cancel=not overlaps_units,
        reports_unit_lateness=not overlaps_units,
    )

    def create_adapter() -> CoordinatorAdapter:
        if overlaps_units:
            return OverlappedPersonaPlexAdapter(
                client,
                request_builder=lambda session: build_session_request(
                    pipeline_config, session, moshi=moshi
                ),
                output_converter=PersonaPlexOutputConverter(),
                input_sample_rate_hz=SAMPLE_RATE,
                atomic_consumption=True,
                plugin_output_ports=capabilities.plugin_output_ports,
            )
        else:
            return PersonaPlexRealtimeAdapter(client, pipeline_config, moshi=moshi)

    async def warm_up(timeout_seconds: float) -> None:
        await warm_up_session(
            PersonaPlexRealtimeAdapter(
                client,
                pipeline_config,
                moshi=moshi,
                limits=SessionLimits(operation_timeout_s=timeout_seconds),
            ),
            num_units=pipeline_config.warmup_units,
        )

    if current_platform.is_xpu():
        shorten_scheduler_slice()
        if pipeline_config.max_sessions > 1:
            logger.warning(
                f"max_sessions={pipeline_config.max_sessions}: one Arc Pro B60 keeps up "
                "with one conversation; more fall behind real time together"
            )
        else:
            pass
    else:
        pass
    return RealtimeDeployment(
        capabilities=capabilities,
        adapter_factory=create_adapter,
        limits=runtime_limits_for_pipeline(pipeline_config),
        max_connections=pipeline_config.max_sessions,
        warmup=(
            warm_up
            if current_platform.is_xpu() and pipeline_config.warmup_units
            else None
        ),
    )


__all__ = [
    "PersonaPlexOutputConverter",
    "PersonaPlexRealtimeAdapter",
    "build_session_request",
    "create_realtime_deployment",
    "warm_up_session",
]
