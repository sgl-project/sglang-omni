# SPDX-License-Identifier: Apache-2.0
"""Serves Magenta RealTime 3 over /v1/realtime: live audio in, accompaniment out on every 40 ms frame."""

from __future__ import annotations

import asyncio
from functools import partial

from sglang_omni.client.client import Client
from sglang_omni.models.magenta_rt3.components.spectrostream import (
    AUDIO_CHANNELS,
    SAMPLE_RATE_HZ,
    SAMPLES_PER_FRAME,
)
from sglang_omni.models.magenta_rt3.config import (
    FRAMES_PER_UNIT,
    INGEST_STAGE,
    MagentaRT3SessionPipelineConfig,
)
from sglang_omni.models.magenta_rt3.session_hooks import (
    APPLY_FROM_SAMPLE,
    session_control_request,
)
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import OutputChunk, SessionLimits, TimedChunk
from sglang_omni.proto.streams import CONFIGURE, CONTROL, SESSION_CONTROL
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
    TurnFailure,
)
from sglang_omni.serve.realtime.output_buffer import envelope_size_bytes
from sglang_omni.serve.realtime.schema import SessionConfiguration
from sglang_omni.serve.realtime.types import (
    MAX_BUFFERED_INPUT_S,
    MS_PER_SECOND,
    PCM16_BYTES_PER_SAMPLE,
    Capabilities,
    Envelope,
    OutputBudgetError,
    ProtocolError,
    RuntimeLimits,
    Unit,
)

SAMPLING_PARAMETERS = ("temperature", "top_k", "seed", "magenta_rt3")
UNIT_SAMPLES = FRAMES_PER_UNIT * SAMPLES_PER_FRAME
# Note (Junnan Li): The warm-up steps each stream past its first frame, which yields silence without a model step.
WARMUP_UNITS_PER_STREAM = 2


def session_params(session: SessionConfiguration) -> dict[str, object]:
    """The session fields the stream's controls come from, checked against the model's ranges."""
    params: dict[str, object] = {
        "sampling": session.get("sglang", {}).get("sampling", {}),
        "instructions": session.get("instructions"),
    }
    try:
        session_control_request(params)
    except ValueError as exc:
        raise ProtocolError(
            "invalid_request", str(exc), "session.sglang.sampling"
        ) from exc
    return params


def check_style_sources(
    session: SessionConfiguration, params: dict[str, object]
) -> None:
    reference_audio = session.get("sglang", {}).get("reference_audio")
    model_controls = params["sampling"].get("magenta_rt3", {})
    if reference_audio is not None and "style_tokens" in model_controls:
        raise ProtocolError(
            "invalid_request",
            "set style_tokens or style prompts, not both",
            "session.sglang.reference_audio",
        )
    else:
        pass


class MagentaRT3OutputConverter:
    """The accompaniment of a session is one response, audio only, finished when the input ends."""

    def __init__(self) -> None:
        self.response_id: str | None = None
        self.item_id: str | None = None

    def __call__(self, output: OutputChunk) -> list[OutputEvent]:
        events: list[OutputEvent] = []
        if self.response_id is None:
            session_identity = output.session_identity
            self.response_id = f"{session_identity.id}-o{session_identity.open_index}"
            self.item_id = self.response_id + "-message"
            events.append(ResponseStarted(self.response_id))
        else:
            pass
        if output.payload:
            events.append(AudioDelta(self.response_id, self.item_id, output.payload))
        else:
            pass
        if output.eos:
            events.append(AudioFinished(self.response_id, self.item_id))
            events.append(
                ResponseFinished(
                    self.response_id,
                    self.item_id,
                    "",
                    True,
                    "completed",
                    "input_audio_ended",
                )
            )
            self.response_id = None
        else:
            pass
        return events


class MagentaRT3RealtimeAdapter(CoordinatorAdapter):
    """Sends hot updates to the ingest stage, which applies each from the first unit received after it."""

    def __init__(
        self, client: Client, *, session_limits: SessionLimits | None = None
    ) -> None:
        self.params: dict[str, object] | None = None
        super().__init__(
            client,
            request_builder=self.build_session_request,
            output_converter=MagentaRT3OutputConverter(),
            input_sample_rate_hz=SAMPLE_RATE_HZ,
            atomic_consumption=True,
            deliver_partial_audio=True,
            limits=session_limits,
        )

    def queue_output_events(self, output: OutputChunk) -> int:
        """Match CoordinatorAdapter's per-unit limits and audio prefix using WebSocket byte counts."""
        audio_prefix_count = 0
        for event in self.output_converter(output):
            event_size_bytes = envelope_size_bytes(Envelope(event=event))
            if (
                self.unit_output_count >= self.limits.max_output_chunks
                or self.unit_output_bytes + event_size_bytes
                > self.limits.max_output_bytes
            ):
                raise OutputBudgetError("native unit output budget exhausted")
            else:
                pass
            self.unit_output_events.append(event)
            self.unit_output_bytes += event_size_bytes
            self.unit_output_count += 1
            if self.deliver_partial_audio and isinstance(event, AudioDelta):
                audio_prefix_count = len(self.unit_output_events)
            else:
                pass
        return audio_prefix_count

    def build_session_request(self, session: SessionConfiguration) -> OmniRequest:
        """The session's controls and output channel count, plus its reference audio as an audio style prompt."""
        self.params = session_params(session)
        # Note (Junnan Li): Fixed at admission, so it rides on the open request and never in the controls a hot update compares.
        request_params = {
            **self.params,
            "output_channels": session["audio"]["output"]["format"].get("channels", 1),
        }
        check_style_sources(session, self.params)
        reference_audio = session.get("sglang", {}).get("reference_audio")
        if reference_audio is None:
            return OmniRequest(inputs=None, params=request_params)
        else:
            return OmniRequest(
                inputs=None,
                params={**request_params, "style_audio": reference_audio.data},
            )

    async def update_at_input(
        self, config: SessionConfiguration, accepted_samples: int
    ) -> None:
        """Sends a changed configuration to ingest, applied from the first unit with input received after it.

        Audio the runtime accepted before the update may still wait in its
        buffer, so the control names the unit it starts at.
        """
        assert self.session_identity is not None
        params = session_params(config)
        check_style_sources(config, params)
        if params != self.params:
            await self.client.control_session(
                self.session_identity,
                TimedChunk(
                    CONTROL,
                    0,
                    0,
                    0,
                    {
                        "type": CONFIGURE,
                        **params,
                        APPLY_FROM_SAMPLE: accepted_samples
                        // UNIT_SAMPLES
                        * UNIT_SAMPLES,
                    },
                    format=SESSION_CONTROL,
                ),
                stages=[INGEST_STAGE],
            )
            self.params = params
        else:
            pass


async def warm_up(
    client: Client,
    pipeline_config: MagentaRT3SessionPipelineConfig,
    timeout_seconds: float,
) -> None:
    """Open max_sessions sessions and step every batch size up to it before admission."""
    max_sessions = pipeline_config.max_sessions

    async def discard_output(event: OutputEvent, unit: Unit | None = None) -> None:
        if isinstance(event, TurnFailure):
            raise RuntimeError(event.message)
        else:
            pass

    session: SessionConfiguration = {
        "audio": {
            "input": {"format": {"type": "audio/pcm", "rate": SAMPLE_RATE_HZ}},
            "output": {"format": {"type": "audio/pcm", "rate": SAMPLE_RATE_HZ}},
        }
    }
    pcm = bytes(UNIT_SAMPLES * PCM16_BYTES_PER_SAMPLE)
    adapters = [
        MagentaRT3RealtimeAdapter(
            client, session_limits=SessionLimits(operation_timeout_s=timeout_seconds)
        )
        for _ in range(max_sessions)
    ]
    unit_counts = [0] * max_sessions

    async def step_unit(index: int) -> None:
        unit_index = unit_counts[index]
        unit_counts[index] += 1
        await adapters[index].process(
            Unit(
                index=unit_index,
                start_sample=unit_index * UNIT_SAMPLES,
                pcm=pcm,
                real_samples=UNIT_SAMPLES,
            )
        )

    try:
        for index, adapter in enumerate(adapters):
            await adapter.open(f"magenta-rt3-warmup-{index}", session, discard_output)
        for batch_size in range(1, max_sessions + 1):
            for _ in range(WARMUP_UNITS_PER_STREAM):
                await asyncio.gather(*(step_unit(index) for index in range(batch_size)))
    finally:
        for adapter in adapters:
            await adapter.close()


def create_realtime_deployment(
    client: Client, pipeline_config: MagentaRT3SessionPipelineConfig
) -> RealtimeDeployment:
    return RealtimeDeployment(
        capabilities=Capabilities(
            input_sample_rate_hz=SAMPLE_RATE_HZ,
            output_sample_rate_hz=SAMPLE_RATE_HZ,
            output_modalities=("audio",),
            native_unit_ms=UNIT_SAMPLES * MS_PER_SECOND // SAMPLE_RATE_HZ,
            tail_policy="pad",
            sampling_parameters=SAMPLING_PARAMETERS,
            supports_sampling_updates=True,
            supports_instruction_updates=True,
            supports_reference_audio=True,
            input_channels=(1, AUDIO_CHANNELS),
            output_channels=(1, AUDIO_CHANNELS),
        ),
        adapter_factory=partial(MagentaRT3RealtimeAdapter, client),
        limits=runtime_limits_for_pipeline(
            pipeline_config,
            RuntimeLimits(
                max_input_bytes=MAX_BUFFERED_INPUT_S
                * SAMPLE_RATE_HZ
                * AUDIO_CHANNELS
                * PCM16_BYTES_PER_SAMPLE
            ),
        ),
        max_connections=pipeline_config.max_sessions,
        warmup=partial(warm_up, client, pipeline_config),
    )


__all__ = [
    "MagentaRT3OutputConverter",
    "MagentaRT3RealtimeAdapter",
    "create_realtime_deployment",
    "session_params",
]
