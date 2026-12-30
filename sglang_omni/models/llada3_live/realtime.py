# SPDX-License-Identifier: Apache-2.0
"""Expose LLaDA3.0-Live sessions through the shared realtime protocol."""

from __future__ import annotations

import asyncio
import json
from collections import deque
from dataclasses import replace
from functools import partial

from sglang_omni.client.client import Client
from sglang_omni.models.llada3_live.config import (
    DECISION_FORMAT,
    DELEGATION_FUNCTION,
    INPUT_SAMPLE_RATE_HZ,
    NATIVE_UNIT_MILLISECONDS,
    OUTPUT_SAMPLE_RATE_HZ,
    TALKER_STAGE,
    UNIT_SAMPLES,
    LLaDA3LivePipelineConfig,
)
from sglang_omni.models.llada3_live.duplex_live.duplex_protocol import BOUNDARY_TOKENS
from sglang_omni.proto.session import OutputChunk, SessionLimits, TimedChunk
from sglang_omni.proto.streams import (
    CONTROL,
    INTERRUPT,
    PCM16,
    SESSION_CONTROL,
    TEXT,
    TOOL,
    TOOL_CALL,
    AudioPort,
    PluginPort,
    SessionPorts,
)
from sglang_omni.serve.realtime.manager import (
    RealtimeDeployment,
    runtime_limits_for_pipeline,
)
from sglang_omni.serve.realtime.output import (
    FunctionCallFinished,
    OutputEvent,
    TurnFailure,
)
from sglang_omni.serve.realtime.schema import SessionConfiguration
from sglang_omni.serve.realtime.session_bridge import SessionBridge
from sglang_omni.serve.realtime.types import (
    Capabilities,
    OutputSink,
    ProtocolError,
    Unit,
)

PORTS = SessionPorts(
    input=(AudioPort(PCM16, INPUT_SAMPLE_RATE_HZ),),
    output=AudioPort(PCM16, OUTPUT_SAMPLE_RATE_HZ),
    unit_ms=NATIVE_UNIT_MILLISECONDS,
    controls=frozenset({INTERRUPT}),
    plugin_output=(PluginPort(TEXT, DECISION_FORMAT),),
)
PCM16_BYTES_PER_SAMPLE = 2
# The reference server steps five silent chunks at every session count before it admits calls.
WARM_UP_UNITS = 5


class LLaDA3LiveRealtimeAdapter(SessionBridge):
    """The Session bridge with the Thinker's whole units, the client's stop and the calls a delegation makes."""

    def __init__(
        self, client: Client, *, session_limits: SessionLimits | None = None
    ) -> None:
        super().__init__(client, PORTS, limits=session_limits)
        self.projections[(TOOL, TOOL_CALL)] = self.on_tool_call
        self.call_response_id: str | None = None
        self.call_count = 0
        self.queued_outputs: deque[OutputChunk] = deque()

    async def open(
        self, session_id: str, config: SessionConfiguration, emit: OutputSink
    ) -> None:
        instructions = config.get("instructions") or ""
        if any(token in instructions for token in BOUNDARY_TOKENS):
            raise ProtocolError(
                "invalid_value",
                "instructions cannot contain the tokens that frame messages and audio",
                "session.instructions",
            )
        else:
            await super().open(session_id, config, emit)

    async def process(self, unit: Unit) -> int:
        # Note (Junnan Li): The Thinker hears whole 400 ms chunks, so the padding of the last unit goes to it too.
        await super().process(
            replace(unit, real_samples=len(unit.pcm) // PCM16_BYTES_PER_SAMPLE)
        )
        return unit.real_samples

    async def cancel(self) -> None:
        """Stop the speech of the replies the client may still be hearing; the Thinker keeps what it wrote."""
        await self.client.control_session(
            self.session_identity,
            TimedChunk(
                CONTROL,
                self.input_end_ms,
                0,
                0,
                {"type": INTERRUPT},
                format=SESSION_CONTROL,
            ),
            stages=[TALKER_STAGE],
        )

    def project(self, output: OutputChunk) -> list[OutputEvent]:
        if (
            self.response_id is not None
            and output.turn is not None
            and output.turn > self.response_turn
        ):
            # note (Junnan Li): A reply that follows a delegation starts while the acknowledgement is still playing. Its audio waits behind that audio; its text and calls wait here, so each response carries its own.
            self.queued_outputs.append(output)
            return []
        else:
            events = super().project(output)
            while self.queued_outputs and (
                self.response_id is None
                or self.queued_outputs[0].turn == self.response_turn
            ):
                events.extend(super().project(self.queued_outputs.popleft()))
            return events

    def on_tool_call(self, output: OutputChunk) -> list[OutputEvent]:
        events = self.start_response(output.turn)
        if self.call_response_id != self.response_id:
            self.call_response_id = self.response_id
            self.call_count = 0
        else:
            pass
        for call in output.payload["calls"]:
            self.call_count += 1
            events.append(
                FunctionCallFinished(
                    response_id=self.response_id,
                    item_id=call["id"],
                    output_index=self.call_count,
                    call_id=call["id"],
                    name=call["name"],
                    arguments=json.dumps(call["arguments"], ensure_ascii=False),
                )
            )
        return events


async def warm_up(
    client: Client, pipeline_config: LLaDA3LivePipelineConfig, timeout_seconds: float
) -> None:
    """Step silent chunks at every session count up to max_sessions: the prefill kernels specialize by batch shape."""

    async def discard_output(event: OutputEvent, unit: Unit | None = None) -> None:
        if isinstance(event, TurnFailure):
            raise RuntimeError(event.message)
        else:
            pass

    session: SessionConfiguration = {
        "audio": {
            "input": {"format": {"type": "audio/pcm", "rate": INPUT_SAMPLE_RATE_HZ}}
        }
    }
    pcm = bytes(UNIT_SAMPLES * PCM16_BYTES_PER_SAMPLE)
    for session_count in range(1, pipeline_config.max_sessions + 1):
        adapters = [
            LLaDA3LiveRealtimeAdapter(
                client,
                session_limits=SessionLimits(operation_timeout_s=timeout_seconds),
            )
            for _ in range(session_count)
        ]
        try:
            for index, adapter in enumerate(adapters):
                await adapter.open(
                    f"llada3-live-warmup-{session_count}-{index}",
                    session,
                    discard_output,
                )
            for unit_index in range(WARM_UP_UNITS):
                await asyncio.gather(
                    *(
                        adapter.process(
                            Unit(
                                index=unit_index,
                                start_sample=unit_index * UNIT_SAMPLES,
                                pcm=pcm,
                                real_samples=UNIT_SAMPLES,
                            )
                        )
                        for adapter in adapters
                    )
                )
        finally:
            await asyncio.gather(
                *(adapter.close() for adapter in adapters), return_exceptions=True
            )


def create_realtime_deployment(
    client: Client, pipeline_config: LLaDA3LivePipelineConfig
) -> RealtimeDeployment:
    return RealtimeDeployment(
        capabilities=Capabilities(
            input_sample_rate_hz=INPUT_SAMPLE_RATE_HZ,
            output_sample_rate_hz=OUTPUT_SAMPLE_RATE_HZ,
            output_modalities=("audio", "text"),
            max_granted_modalities=2,
            native_unit_ms=NATIVE_UNIT_MILLISECONDS,
            tail_policy="pad",
            function_names=(DELEGATION_FUNCTION,),
            supports_cancel=True,
            plugin_output_ports=PORTS.plugin_output,
        ),
        adapter_factory=partial(LLaDA3LiveRealtimeAdapter, client),
        limits=runtime_limits_for_pipeline(pipeline_config),
        max_connections=pipeline_config.max_sessions,
        warmup=partial(warm_up, client, pipeline_config),
    )
