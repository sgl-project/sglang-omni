# SPDX-License-Identifier: Apache-2.0
"""Expose duplex turns and asynchronous task requests on the Realtime API."""

import asyncio
import json
from collections import deque
from dataclasses import replace
from functools import partial

from sglang_omni.client.client import Client
from sglang_omni.models.llada3_live.config import (
    BLOCK_MS,
    DECISION_FORMAT,
    OUTPUT_RATE_HZ,
    PREFILL_CUDA_GRAPH_TOKEN_COUNTS,
    SAMPLE_RATE_HZ,
    SAMPLES_PER_BLOCK,
    TOOL_NAME,
    LLaDA3LivePipelineConfig,
)
from sglang_omni.models.llada3_live.engine import ThinkerBuilder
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
    SessionPorts,
)
from sglang_omni.proto.tools import ToolResponse, tool_response_chunk
from sglang_omni.scheduling.generation_batch_policy import (
    build_generation_batch_overrides,
)
from sglang_omni.serve.realtime.manager import (
    RealtimeDeployment,
    runtime_limits_for_pipeline,
)
from sglang_omni.serve.realtime.output import (
    FunctionCallFinished,
    OutputEvent,
    TurnFailure,
    UnitDecision,
)
from sglang_omni.serve.realtime.session_bridge import SessionBridge, capabilities_of
from sglang_omni.serve.realtime.types import ProtocolError, Unit

PORTS = SessionPorts(
    input=(AudioPort(PCM16, SAMPLE_RATE_HZ),),
    output=AudioPort(PCM16, OUTPUT_RATE_HZ),
    unit_ms=BLOCK_MS,
    controls=frozenset({INTERRUPT}),
    sampling_parameters=("temperature", "top_p", "top_k", "repetition_penalty"),
)


class LiveSession(SessionBridge):
    def __init__(self, client: Client, limits: SessionLimits | None = None) -> None:
        super().__init__(client, PORTS, limits=limits)
        self.projections[(TEXT, DECISION_FORMAT)] = self.decision
        self.projections[(TOOL, TOOL_CALL)] = self.delegate
        self.pending: deque[OutputChunk] = deque()
        self.tool_index = 0
        self.tool_turn = None
        self.unanswered: set[str] = set()

    async def cancel(self) -> None:
        # note (SolarisAdams): Preempting an audio append would discard the decision the bridge is waiting for.
        if self.response_id is None:
            return
        else:
            turn = self.response_turn
        assert self.session_identity is not None
        await self.client.control_session(
            self.session_identity,
            TimedChunk(
                CONTROL,
                self.input_end_ms,
                0,
                0,
                {"type": INTERRUPT},
                format=SESSION_CONTROL,
                turn=turn,
            ),
            stages=["talker"],
        )

    async def answer_call(self, call_id: str, output: str) -> None:
        if call_id not in self.unanswered:
            raise ProtocolError(
                "invalid_request", "Unknown or already answered task", "item.call_id"
            )
        elif not output.strip() or len(output) > 2048:
            raise ProtocolError(
                "invalid_request",
                "Expected a nonempty task summary of up to 2048 characters",
                "item.output",
            )
        else:
            response = ToolResponse(id=call_id, name=TOOL_NAME, response=output)
            await self.client.control_session(
                self.session_identity,
                tool_response_chunk([response], None),
                stages=["thinker"],
            )
            self.unanswered.remove(call_id)

    async def process(self, unit: Unit) -> int:
        # note (SolarisAdams): The audio tower needs a complete final block. Bill only the samples received.
        await super().process(replace(unit, real_samples=len(unit.pcm) // 2))
        return unit.real_samples

    def project(self, output: OutputChunk) -> list[OutputEvent]:
        # note (SolarisAdams): Text for the next turn can arrive before the current audio drains.
        if (
            self.response_id is not None
            and output.turn is not None
            and output.turn > self.response_turn
        ):
            self.pending.append(output)
            return []
        else:
            events = super().project(output)
        while self.pending and (
            self.response_id is None or self.pending[0].turn == self.response_turn
        ):
            events.extend(super().project(self.pending.popleft()))
        return events

    def decision(self, output: OutputChunk) -> list[OutputEvent]:
        return [UnitDecision(**output.payload)]

    def delegate(self, output: OutputChunk) -> list[OutputEvent]:
        events = self.start_response(output.turn)
        if self.tool_turn != output.turn:
            self.tool_turn = output.turn
            self.tool_index = 0
        else:
            pass
        for call in output.payload["calls"]:
            self.unanswered.add(call["id"])
            self.tool_index += 1
            events.append(
                FunctionCallFinished(
                    response_id=self.response_id,
                    item_id=call["id"],
                    output_index=self.tool_index,
                    call_id=call["id"],
                    name=TOOL_NAME,
                    arguments=json.dumps(call["arguments"], ensure_ascii=False),
                )
            )
        return events


def largest_prefill_graph(pipeline_config: LLaDA3LivePipelineConfig) -> int:
    engine = pipeline_config.stage_named("thinker").engine
    builder = ThinkerBuilder(pipeline_config.max_sessions, tp_rank=0, nccl_port=None)
    resolved = build_generation_batch_overrides(
        server_args_overrides=engine.overrides() if engine is not None else {},
        **builder.generation_defaults(dtype="bfloat16"),
    )
    return resolved.get("cuda_graph_max_bs_prefill") or max(
        PREFILL_CUDA_GRAPH_TOKEN_COUNTS
    )


async def warmup(
    client: Client, capacity: int, largest_graph: int, timeout_s: float
) -> None:
    """Compile the SRT prompt and streaming kernels before admitting calls."""

    async def discard(event: OutputEvent, unit: Unit | None = None) -> None:
        if isinstance(event, TurnFailure):
            raise RuntimeError(event.message)
        else:
            pass

    limits = SessionLimits(operation_timeout_s=timeout_s)
    audio = {"input": {"format": {"type": "audio/pcm", "rate": SAMPLE_RATE_HZ}}}
    # note (buffett0323): With prefill graphs on, only batches longer than every captured size run eagerly. Their kernels specialize by one or several new calls and by whether the token count divides by 16, so open 16 consecutive lengths and then a full batch.
    words = largest_graph + 1
    batches = [[words + n] for n in range(16)] + [[words] * capacity]
    for n, batch in enumerate(batches):
        opening = [LiveSession(client, limits) for _ in batch]
        try:
            await asyncio.gather(
                *(
                    session.open(
                        f"llada-live-warmup-prompt-{n}-{i}",
                        {"audio": audio, "instructions": " ".join(["hello"] * length)},
                        discard,
                    )
                    for i, (session, length) in enumerate(zip(opening, batch))
                )
            )
        finally:
            await asyncio.gather(*(session.close() for session in opening))
    sessions = []
    pcm = bytes(SAMPLES_PER_BLOCK * 2)
    try:
        # note (SolarisAdams): The short prefill kernels specialize by batch size. Reuse already opened sessions while growing the batch, keeping their KV intact.
        for n in range(capacity):
            adapter = LiveSession(client, limits)
            sessions.append(adapter)
            await adapter.open(f"llada-live-warmup-{n}", {"audio": audio}, discard)
            await asyncio.gather(
                *(
                    session.process(
                        Unit(
                            index=n - i,
                            start_sample=(n - i) * SAMPLES_PER_BLOCK,
                            pcm=pcm,
                            real_samples=SAMPLES_PER_BLOCK,
                        )
                    )
                    for i, session in enumerate(sessions)
                )
            )
    finally:
        await asyncio.gather(*(session.close() for session in sessions))


def create_deployment(
    client: Client, pipeline_config: LLaDA3LivePipelineConfig
) -> RealtimeDeployment:
    capabilities = replace(
        capabilities_of(PORTS),
        interaction="native",
        output_modalities=("audio", "text"),
        tail_policy="pad",
        function_names=(TOOL_NAME,),
        ordered_tool_inputs=True,
    )
    return RealtimeDeployment(
        capabilities=capabilities,
        adapter_factory=partial(LiveSession, client),
        limits=runtime_limits_for_pipeline(pipeline_config),
        max_connections=pipeline_config.max_sessions,
        warmup=partial(
            warmup,
            client,
            pipeline_config.max_sessions,
            largest_prefill_graph(pipeline_config),
        ),
    )
